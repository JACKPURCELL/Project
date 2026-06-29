"""Shared helpers for the SFT data-construction pipeline.

Portable project-root resolution, config loading, MIND parsing helpers, profile
rendering, and the prompt-format builder. Imported by build_sft_inputs.py,
build_conflict_samples.py, build_pseudo_queries.py, filter_by_recall.py, assemble_sft.py.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["personalized", "exploratory", "trending", "zeitgeist"]

# Diversity levels (the <div> the policy conditions on). Ordered broad -> focused.
# high   = broad   (category-level, wide net)        — was 0.8
# medium = medium  (sub-topic level)                 — was 0.5
# low    = focused (specific niche / named event)    — was 0.2
DIVS = ["high", "medium", "low"]
_LEGACY_DIV = {"0.8": "high", "0.5": "medium", "0.2": "low"}


def canon_div(k) -> str:
    """Normalize a div key to the canonical word form. Maps legacy numeric keys
    (0.8/0.5/0.2) to high/medium/low; passes word forms through unchanged. Lets new
    code read both old (numeric) and new (word) caches/parquets."""
    return _LEGACY_DIV.get(str(k), str(k))


def load_config() -> dict:
    with open(PROJECT_ROOT / "config_sft.yaml") as f:
        return yaml.safe_load(f)


def ppath(rel: str) -> Path:
    """Resolve a repo-relative path against the portable project root."""
    return PROJECT_ROOT / rel


# ---------- MIND parsing ----------

def parse_history(s) -> list[str]:
    if not s or (isinstance(s, float) and pd.isna(s)):
        return []
    return str(s).split()


def parse_impressions(s) -> list[tuple[str, int]]:
    """'-'-suffixed impression tokens -> [(news_id, label)]."""
    if not s or (isinstance(s, float) and pd.isna(s)):
        return []
    out = []
    for tok in str(s).split():
        dash = tok.rfind("-")
        if dash <= 0:
            continue
        try:
            out.append((tok[:dash], int(tok[dash + 1:])))
        except ValueError:
            continue
    return out


# ---------- Category helpers ----------

def category_counter(news_ids, cat_of: dict) -> Counter:
    return Counter(cat_of[n] for n in news_ids if cat_of.get(n))


def top_categories(news_ids, cat_of: dict, k: int) -> list[str]:
    return [c for c, _ in category_counter(news_ids, cat_of).most_common(k)]


# ---------- PROFILE rendering ----------

def render_profile(prof_row: dict, mode: str) -> str:
    """Render a stored profile (interests / summary / nl fields) into prompt text.

    mode: "structured" -> 'INTERESTS: ...\\nSUMMARY: ...'
          "nl"         -> the NL paragraph
          "both"       -> structured + NL
    Falls back gracefully when fields are missing (cold-start / empty profile).
    """
    interests = prof_row.get("interests")
    if interests is None:
        interests = prof_row.get("profile_interests")
    if interests is None:
        interests = []
    if hasattr(interests, "tolist"):  # numpy array from parquet
        interests = interests.tolist()
    interests = [str(x) for x in interests]
    summary = (prof_row.get("profile_summary") or "").strip()
    nl = (prof_row.get("profile_nl") or "").strip()

    if not interests and not summary and not nl:
        return "none"

    structured = ""
    if interests or summary:
        parts = []
        if interests:
            parts.append("INTERESTS: " + ", ".join(interests))
        if summary:
            parts.append("SUMMARY: " + summary)
        structured = "\n".join(parts)

    if mode == "nl":
        return nl or structured or "none"
    if mode == "both":
        return "\n".join(x for x in (structured, nl) if x) or "none"
    # default: structured
    return structured or nl or "none"


def render_session(session_items: list[str], title_of: dict, cat_of: dict) -> str:
    """Render SESSION as '[category] title' lines; 'none' if empty (spec: empty => 'none')."""
    if not session_items:
        return "none"
    lines = []
    for nid in session_items:
        t = title_of.get(nid)
        if t:
            lines.append(f"- [{cat_of.get(nid, '?')}] {t}")
    return "\n".join(lines) if lines else "none"


# ---------- Prompt assembly (the 4-field SFT input; spec §3) ----------

INTENT_LABEL = {
    "personalized": "Personalized",
    "exploratory": "Exploratory",
    "trending": "Trending",
    "zeitgeist": "Zeitgeist",
}


def build_prompt(profile_text: str, session_text: str, context_text: str, source: str) -> str:
    """Per-intent prompt: a single [INTENT] (the original SFT-spec format)."""
    ctx = context_text.strip() if context_text else ""
    if not ctx:
        ctx = "none"
    return (
        f"[PROFILE]\n{profile_text}\n\n"
        f"[SESSION]\n{session_text}\n\n"
        f"[CONTEXT]\n{ctx}\n\n"
        f"[INTENT] {INTENT_LABEL[source]}"
    )


def build_joint_prompt(profile_text: str, session_text: str, context_text: str,
                       sources: list[str]) -> str:
    """Joint prompt: list ALL intents in [INTENT] (matches the proposal interface —
    one policy generates one query per intent each time). CONTEXT carries the shared
    per-time signals (trending + zeitgeist) for whichever intents need them."""
    ctx = context_text.strip() if context_text else ""
    if not ctx:
        ctx = "none"
    labels = ", ".join(INTENT_LABEL[s] for s in sources)
    return (
        f"[PROFILE]\n{profile_text}\n\n"
        f"[SESSION]\n{session_text}\n\n"
        f"[CONTEXT]\n{ctx}\n\n"
        f"[INTENT] {labels}"
    )


def build_joint_completion(query_by_source: dict, sources: list[str]) -> str:
    """One labeled query per intent (single-query-per-intent form)."""
    return "\n".join(f"{INTENT_LABEL[s]}: {query_by_source[s]}" for s in sources if s in query_by_source)


def build_joint_completion_multi(queries_by_source: dict, sources: list[str]) -> str:
    """Variable-count completion: each intent emits its allocated list of queries, one per line,
    each labeled with the intent (so per-source recall eval stays clean)."""
    lines = []
    for s in sources:
        for q in queries_by_source.get(s, []):
            lines.append(f"{INTENT_LABEL[s]}: {q}")
    return "\n".join(lines)


def join_contexts(trending_text: str, zeitgeist_text: str) -> str:
    """Merge the two per-time contexts into the single CONTEXT field of a joint prompt."""
    parts = []
    if trending_text and trending_text.strip():
        parts.append("TRENDING: " + trending_text.strip())
    if zeitgeist_text and zeitgeist_text.strip():
        parts.append("ZEITGEIST: " + zeitgeist_text.strip())
    return "\n".join(parts)


# ---------- Pseudo-query construction (shared by Step 3 + example renderer) ----------
# Human-readable phrases for MIND's ~17 top-level categories.
CAT_PHRASE = {
    "news": "news and current affairs", "sports": "sports", "finance": "finance and business",
    "travel": "travel", "lifestyle": "lifestyle", "video": "video features",
    "foodanddrink": "food and drink", "weather": "weather", "autos": "automotive",
    "health": "health and wellness", "entertainment": "entertainment", "tv": "television",
    "music": "music", "movies": "movies", "kids": "kids and family", "games": "gaming",
    "northamerica": "regional news", "middleeast": "regional news",
}

TEMPLATES = {
    "personalized": ["personalized {topic} news updates analysis", "user interest {topic} coverage",
                     "long term preference {topic} reporting"],
    "exploratory": ["exploratory novel category {topic} news", "outside usual interests {topic} discovery",
                    "broaden reading {topic} stories"],
    "trending": ["trending popular current {topic} news", "high click volume {topic} stories today",
                 "widely read {topic} news now"],
    "zeitgeist": ["breaking current event {topic} news", "zeitgeist burst entity {topic} developments",
                  "major today event {topic} coverage"],
}


def cat_phrase(cat: str) -> str:
    return CAT_PHRASE.get(cat, (cat or "general").replace("-", " "))


def join_phrases(phrases: list[str]) -> str:
    phrases = [p for p in phrases if p]
    if not phrases:
        return "general interest"
    if len(phrases) == 1:
        return phrases[0]
    return ", ".join(phrases[:-1]) + " and " + phrases[-1]


def context_categories(context_text: str, top_n: int) -> list[str]:
    """Pull category names out of a trending-context string's 'categories: a (n), b (n)' head."""
    if not context_text:
        return []
    low = context_text.lower()
    cats = [c for c in CAT_PHRASE if c in low]
    # rank by first appearance (proxy for prominence in the 'Top trending categories:' list)
    cats.sort(key=lambda c: low.find(c))
    return cats[:top_n]


# ---------- Retrieval document rendering ----------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def simple_tokenize(text: str) -> list[str]:
    """Shared lexical tokenizer for BM25-style scoring."""
    return _TOKEN_RE.findall((text or "").lower())


def bm25_scores(query_tokens: list[str], docs_tokens: list[list[str]],
                k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Small-corpus Okapi BM25 scorer for per-impression pools.

    Avoids an external rank_bm25 dependency. Query term frequency is ignored, matching the
    standard retrieval use here where internal queries are short keyword/entity sets.
    """
    n_docs = len(docs_tokens)
    if n_docs == 0:
        return []
    qterms = list(dict.fromkeys(query_tokens))
    if not qterms:
        return [0.0] * n_docs
    lens = [len(d) for d in docs_tokens]
    avgdl = sum(lens) / max(1, n_docs)
    counters = [Counter(d) for d in docs_tokens]
    df = {t: sum(1 for c in counters if c.get(t, 0) > 0) for t in qterms}
    scores = []
    for dl, cnt in zip(lens, counters):
        denom_norm = k1 * (1 - b + b * (dl / avgdl if avgdl else 0.0))
        score = 0.0
        for t in qterms:
            tf = cnt.get(t, 0)
            if tf <= 0:
                continue
            idf = math.log(1 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * (tf * (k1 + 1)) / (tf + denom_norm)
        scores.append(score)
    return scores


def load_entity_labels(cfg: dict) -> dict:
    """Load Wikidata id -> label if the processed entity vocab exists; otherwise return {}."""
    rel = cfg.get("paths", {}).get("entity_vocab_parquet", "data/processed/entity_vocab.parquet")
    path = ppath(rel)
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    if "entity_id" not in df or "label" not in df:
        return {}
    return dict(zip(df["entity_id"], df["label"]))


def _clean_meta_text(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    return str(x).replace("_", " ").replace("-", " ").strip()


def _entity_text(entity_ids, entity_labels: dict) -> str:
    if entity_ids is None or (isinstance(entity_ids, float) and pd.isna(entity_ids)):
        return ""
    if hasattr(entity_ids, "tolist"):
        entity_ids = entity_ids.tolist()
    if not isinstance(entity_ids, (list, tuple, set)):
        return ""
    vals = []
    for eid in entity_ids:
        lab = entity_labels.get(eid)
        vals.append(str(lab or eid).strip())
    return " ".join(v for v in vals if v)


def build_news_doc_texts(news_meta: pd.DataFrame, cfg: dict | None = None,
                         entity_labels: dict | None = None) -> list[str]:
    """Render news as metadata-enriched retrieval documents.

    The policy emits internal retrieval queries, so the doc side should expose stable,
    online-available fields: category, subcategory, title, abstract, and entity labels.
    Field weights are implemented by repetition to work for both BM25 and dense encoders.
    """
    cfg = cfg or {}
    rfcfg = cfg.get("retrieval", {})
    weights = rfcfg.get("doc_field_weights", {}) or {}
    w = {
        "category": int(weights.get("category", 3)),
        "subcategory": int(weights.get("subcategory", 3)),
        "title": int(weights.get("title", 2)),
        "abstract": int(weights.get("abstract", 1)),
        "entities": int(weights.get("entities", 2)),
    }
    entity_labels = entity_labels or {}
    out = []
    for r in news_meta.itertuples(index=False):
        fields = {
            "category": _clean_meta_text(getattr(r, "category", "")),
            "subcategory": _clean_meta_text(getattr(r, "subcategory", "")),
            "title": _clean_meta_text(getattr(r, "title", "")),
            "abstract": _clean_meta_text(getattr(r, "abstract", "")),
            "entities": _entity_text(getattr(r, "entity_ids", []), entity_labels),
        }
        parts = []
        for name in ("category", "subcategory", "title", "abstract", "entities"):
            if fields[name] and w[name] > 0:
                parts.extend([fields[name]] * w[name])
        out.append(". ".join(parts).strip())
    return out


def build_query_for_source(source: str, *, profile_cats, target_cats, context_cats,
                           session_cats, top_n: int, variety_key: int, variety: bool) -> str:
    """Per-source category-level query. Every intent yields a query even with no target,
    by falling back to its natural field (spec §2.2). Never uses target titles."""
    if source == "personalized":
        base = profile_cats or session_cats or target_cats
    elif source == "exploratory":
        # novel categories: target's (if present) else session cats not in profile
        base = target_cats or [c for c in session_cats if c not in set(profile_cats)] or session_cats
    elif source == "trending":
        base = context_cats or target_cats or profile_cats
    else:  # zeitgeist
        base = context_cats or target_cats or profile_cats
    phrases = [cat_phrase(c) for c in (base[:top_n] if base else [])]
    topic = join_phrases(phrases)
    opts = TEMPLATES[source]
    tmpl = opts[variety_key % len(opts)] if variety else opts[0]
    return tmpl.format(topic=topic)


# ---------- Future-click targets + dynamic allocation ----------

def build_future_targets(targets: pd.DataFrame, future_k: int) -> dict:
    """For each impression, collect the user's NEXT up-to-future_k clicks (from LATER
    impressions) and tag each by the source(s) it qualified for in its OWN impression.

    Returns dict[impression_id] -> {source: [news_id,...]} (future clicks per source) plus:
      '_future_all'  -> ordered list of the next-k news_ids (for next-k recall eval),
      '_origin'      -> dict[news_id -> source impression_id] (which screen each target came
                        from; lets Protocol-B metrics judge each target in its own screen's pool).

    Uses the Week1-2 per-impression source classification already in `targets`.
    """
    t = targets.sort_values(["user_id", "time"]).reset_index(drop=True)
    src_cols = [f"{s}_target" for s in SOURCES]
    # per-impression: which source(s) each clicked news belonged to
    # (a click can be in multiple source target lists — allow-overlap)
    by_imp_news_sources: dict = {}
    for r in t.itertuples(index=False):
        m: dict = {}
        for s in SOURCES:
            for nid in getattr(r, f"{s}_target"):
                m.setdefault(nid, set()).add(s)
        by_imp_news_sources[r.impression_id] = m

    out: dict = {}
    for uid, g in t.groupby("user_id", sort=False):
        rows = list(g.itertuples(index=False))
        n = len(rows)
        # future click stream after row i = concat of rows[i+1..]'s clicked news (in order),
        # each carrying the source-set from the impression it occurred in.
        for i in range(n):
            fut_news: list = []
            fut_src: dict = {s: [] for s in SOURCES}
            origin: dict = {}
            for j in range(i + 1, n):
                imp_id = rows[j].impression_id
                imp_map = by_imp_news_sources.get(imp_id, {})
                for nid, srcs in imp_map.items():
                    if len(fut_news) >= future_k:
                        break
                    fut_news.append(nid)
                    origin.setdefault(nid, imp_id)  # first screen it appears in
                    for s in srcs:
                        fut_src[s].append(nid)
                if len(fut_news) >= future_k:
                    break
            rec = {s: fut_src[s] for s in SOURCES}
            rec["_future_all"] = fut_news
            rec["_origin"] = origin
            out[rows[i].impression_id] = rec
    return out


def build_future_pools(targets: pd.DataFrame, pool_of: dict, future_k: int) -> dict:
    """Eval-protocol B (retrieval): for each impression, the candidate pool = UNION of the
    candidate lists of the FUTURE impressions we drew the next-k clicks from. Guarantees the
    future-click targets are in the pool (they came from these impressions), while staying a
    controlled pool (median ~60) rather than full-corpus (avoids exposure bias).

    Returns dict[impression_id] -> set(news_id) (the merged future pool).
    """
    t = targets.sort_values(["user_id", "time"]).reset_index(drop=True)
    # clicks (any source) per impression
    imp_clicks: dict = {}
    for r in t.itertuples(index=False):
        cl = set()
        for s in SOURCES:
            cl |= set(getattr(r, f"{s}_target"))
        imp_clicks[r.impression_id] = cl

    out: dict = {}
    for uid, g in t.groupby("user_id", sort=False):
        rows = list(g.itertuples(index=False))
        n = len(rows)
        for i in range(n):
            merged: set = set()
            n_clicks = 0
            for j in range(i + 1, n):
                cl = imp_clicks.get(rows[j].impression_id, set())
                if not cl:
                    continue
                merged |= set(pool_of.get(rows[j].impression_id, []))
                n_clicks += len(cl)
                if n_clicks >= future_k:
                    break
            out[rows[i].impression_id] = merged
    return out


def allocation_counts(future_src: dict, min_per: int, max_per: int) -> dict:
    """Per-intent query count = clamp(#future clicks tagged that intent, min_per, max_per).
    Every intent gets >= min_per (>=1 -> no collapse); count floats with near-future recurrence."""
    out = {}
    for s in SOURCES:
        k = len(future_src.get(s, []))
        out[s] = max(min_per, min(k, max_per))
    return out


# ---------- Lookups ----------

def load_news_lookups(news_meta: pd.DataFrame) -> dict:
    return {
        "title_of": dict(zip(news_meta["news_id"], news_meta["title"])),
        "cat_of": dict(zip(news_meta["news_id"], news_meta["category"])),
        "sub_of": dict(zip(news_meta["news_id"], news_meta["subcategory"])),
        "abstract_of": dict(zip(news_meta["news_id"], news_meta["abstract"])),
    }
