"""Shared plumbing for the rebuttal experiments.

One idea holds the whole group together: *every* experiment reads the same persisted
intermediate artefacts, so nothing after the dump step needs a GPU.

The two things that have to be exactly right here:

1. **Row sampling reproduces the published protocol byte-for-byte.** `sample_rows` is a copy of
   the sampling block inside `scripts/eval_*_testset.py` (same concat order, same
   `np.random.default_rng(42)`, same per-intent `rng.choice` sequence). If it drifts, the
   `ORACLE routing` row of A1 stops being the paper's number and the whole comparison loses its
   anchor. `dump_artifacts.py` re-derives the published macro as a gate.

2. **Swapping the intent of a prompt changes only the intent.** The three prompt families all use
   one `USER_TEMPLATE` whose head carries `[INTENT]`/`[INTENT OBJECTIVE]` and whose tail carries
   the context. Verified on Amazon: for the same (user, target) the tails of two intent rows are
   identical strings. So a lane prompt is rebuilt as `new_head + stored_tail`, plus the lane's
   system prompt — never by re-deriving the context, which would risk a silent mismatch with what
   the policy was trained on.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import amazon_multi_intent_prompt as AP  # noqa: E402
import esci_multi_intent_prompt as EP  # noqa: E402
import mind_candidate_aware_intent_prompt as MP  # noqa: E402

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

# --------------------------------------------------------------------------------------
# task registry
# --------------------------------------------------------------------------------------

TASKS = {
    "amazon": dict(
        family="amazon",
        intents=["personalized", "complementary", "trending", "brand_loyalty"],
        test_glob="data/processed/amazon_multi_intent/test-*.parquet",
        per_intent=512,
        retrieval="catalog",
        catalog_dir="data/processed/amazon_qwen3_embedding_4b",
        catalog_ids="item_ids.npy",
        catalog_emb="item_embeddings.npy",
        max_model_len=4608,
        # Table 1 shares (%), used for the natural-frequency weighted average (A2).
        nat_freq={"personalized": 18.9, "complementary": 29.6, "trending": 36.7,
                  "brand_loyalty": 14.8},
    ),
    "mind": dict(
        family="mind",
        intents=["personalized", "exploratory", "trending", "zeitgeist"],
        test_glob="data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet",
        per_intent=512,
        retrieval="pool",
        catalog_dir="data/processed/mind_qwen3_embedding_4b",
        catalog_ids="news_ids.npy",
        catalog_emb="news_embeddings.npy",
        max_model_len=13312,
        nat_freq=None,  # derived from the test split itself, as the published script does
    ),
    "esci": dict(
        family="esci",
        intents=["exact", "substitute", "complement"],
        test_glob="data/processed/esci_multi_intent/test-*.parquet",
        per_intent=400,
        retrieval="catalog",
        catalog_dir="data/processed/esci_qwen3_embedding_4b",
        catalog_ids="item_ids.npy",
        catalog_emb="item_embeddings.npy",
        max_model_len=1536,
        nat_freq={"exact": 76.1, "substitute": 21.6, "complement": 2.3},
    ),
}

# ESCI on its whole 2,723-query test split rather than the published 400-query sample. Same
# everything else; a separate task name keeps the two artefact sets from being paired against each
# other by accident. The published 400-query sample leaves the key ESCI comparison at p=0.059,
# which more queries — not more seeds — is the cheap way to resolve.
TASKS["esci_full"] = dict(TASKS["esci"], per_intent=2723)

# The eligible test targets where no intent rule fires — 57% of the test split, dropped by
# `prepare_amazon_multi_intent_data.py`'s `if not active: continue` and so absent from every
# published number. Lanes stay the four real intents (all of them are generated for every row);
# only the sampling stratum changes, since these rows carry no gold label. Oracle-routed protocols
# are undefined here — score them label-free.
# The 5-intent superset: the four published rules plus `category_shift`, covering 97.9% of eligible
# targets against 45.2%. Both variants sample the *same* rows (same strata, same seed) so the arms
# stay paired; they differ only in how many lanes each generates — five for the retrained policy,
# the original four for the published one, which never saw the fifth system prompt.
_A5_INTENTS = ["personalized", "complementary", "trending", "brand_loyalty", "category_shift"]
TASKS["amazon5"] = dict(
    TASKS["amazon"],
    intents=list(_A5_INTENTS),
    sample_intents=list(_A5_INTENTS),
    test_glob="data/processed/amazon_multi_intent_5/test-*.parquet",
    nat_freq=None,
)
TASKS["amazon5_4lane"] = dict(TASKS["amazon5"], intents=list(TASKS["amazon"]["intents"]))

TASKS["amazon_nointent"] = dict(
    TASKS["amazon"],
    test_glob="data/processed/amazon_nointent/test-*.parquet",
    sample_intents=["none"],
    per_intent=2048,
    nat_freq=None,
)

# The first context header of each task's USER_TEMPLATE. Everything from here on is
# intent-independent, so it can be carried over verbatim from the stored prompt.
CONTEXT_MARKER = {
    "amazon": "[PURCHASE HISTORY]",
    "mind": "[LONG-TERM CLICK HISTORY]",
}


# --------------------------------------------------------------------------------------
# sampling — must stay identical to the published eval scripts
# --------------------------------------------------------------------------------------

def load_test_df(task: str, test_glob: str | None = None) -> pd.DataFrame:
    cfg = TASKS[task]
    files = sorted(Path().glob(test_glob or cfg["test_glob"]))
    if not files:
        raise FileNotFoundError(f"no test parquet for {task}: {test_glob or cfg['test_glob']}")
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    return df


def family(task: str) -> str:
    """The dataset a task name belongs to. `esci_full` is ESCI with a bigger sample."""
    return TASKS[task]["family"]


def sample_rows(task: str, per_intent: int | None = None, seed: int = 42,
                test_glob: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Reproduce the published protocol's sample, verbatim.

    Amazon / MIND: `per_intent` rows drawn independently within each intent stratum.
    ESCI: `per_intent` *query ids* drawn once, then all three relations of each — the ESCI script
    keeps the intents strictly comparable by sharing queries, so its sampling differs in kind.
    """
    cfg = TASKS[task]
    df = load_test_df(task, test_glob)
    n = per_intent or cfg["per_intent"]
    rng = np.random.default_rng(seed)
    true_freq = df["_intent"].value_counts().to_dict()

    if family(task) == "esci":
        qids = np.asarray(sorted(df["extra_info"].map(lambda v: v["query_id"]).unique()))
        pick = set(rng.choice(qids, size=min(n, len(qids)), replace=False).tolist())
        df["_qid"] = df["extra_info"].map(lambda v: v["query_id"])
        sample = df[df["_qid"].isin(pick)].reset_index(drop=True)
    else:
        picks = []
        # `sample_intents` lets a task stratify on labels that are not its lane set. The no-intent
        # complement has one stratum ("none") but still generates all four lanes, because
        # `build_lane_prompts` reads `intents` — without the split these rows would sample empty.
        for it in cfg.get("sample_intents", cfg["intents"]):
            sub = df[df["_intent"] == it]
            k = min(n, len(sub))
            picks.append(sub.loc[rng.choice(sub.index.to_numpy(), size=k, replace=False)])
        sample = pd.concat(picks, ignore_index=True)
    return sample, true_freq


def sample_key(task: str, row) -> str:
    """Identity of the underlying test *sample* — the thing a no-oracle system sees once.

    Amazon and MIND label the same sample under several intents when several rules fire, so the
    key deliberately excludes the intent.
    """
    e = row["extra_info"]
    if family(task) == "amazon":
        return f"{e['user_id']}|{e['target_item']}"
    if family(task) == "mind":
        return str(e["anchor_impression_id"])
    return str(e["query_id"])


def ground_truth(row) -> dict:
    g = row["reward_model"]["ground_truth"]
    return json.loads(g) if isinstance(g, str) else g


def targets_of(task: str, row) -> list[str]:
    g = ground_truth(row)
    if family(task) == "amazon":
        return [str(g["target_item"])]
    if family(task) == "mind":
        return [str(x) for x in g["target_items"]]
    return [str(x) for x in g["positives"]]


# --------------------------------------------------------------------------------------
# prompt construction
# --------------------------------------------------------------------------------------

def _head(task: str, mode: str, intent: str | None) -> str:
    """The intent-carrying head of the user turn, up to (not including) the context marker."""
    if family(task) == "amazon":
        tpl = AP.USER_TEMPLATE.split(CONTEXT_MARKER["amazon"])[0]
        if mode == "perintent":
            return tpl.format(intent_label=AP.INTENT_LABELS[intent],
                              intent_objective=AP.INTENT_OBJECTIVES[intent])
        if mode == "single":
            return tpl.format(intent_label="Next-purchase", intent_objective=AP.SINGLE_OBJECTIVE)
        if mode == "singlemulti":
            return tpl.format(intent_label="Next-purchase (weigh all intents)",
                              intent_objective=AP.SINGLE_MULTI_OBJECTIVE)
    if family(task) == "mind":
        tpl = MP.USER_TEMPLATE_V2.split(CONTEXT_MARKER["mind"])[0]
        if mode == "perintent":
            return tpl.format(intent_label=MP.INTENT_LABELS[intent],
                              intent_objective=MP.INTENT_OBJECTIVES[intent])
        if mode == "single":
            return tpl.format(intent_label="Next-click", intent_objective=MP.SINGLE_OBJECTIVE)
        if mode == "singlemulti":
            return tpl.format(intent_label="Next-click (weigh all intents)",
                              intent_objective=MP.SINGLE_MULTI_OBJECTIVE)
    raise ValueError(f"{task}/{mode}/{intent}")


def _system(task: str, mode: str, intent: str | None) -> str:
    M = {"amazon": AP, "mind": MP}[family(task)]
    if mode == "perintent":
        return M.SYSTEM_PROMPTS[intent]
    if mode == "single":
        return M.SINGLE_SYSTEM if family(task) == "amazon" else M.SINGLE_SYSTEM_PROMPT
    if mode == "singlemulti":
        return M.SINGLE_MULTI_SYSTEM if family(task) == "amazon" else M.SINGLE_MULTI_SYSTEM_PROMPT
    raise ValueError(mode)


def build_messages(task: str, row, mode: str, intent: str | None) -> list[dict[str, str]]:
    """Rebuild the chat messages for one lane of one sample.

    `mode` is one of `perintent` (needs `intent`), `single`, `singlemulti`.
    """
    if family(task) == "esci":
        q = ground_truth(row)["query"]
        if mode == "perintent":
            return EP.build_messages(intent=intent, query=q)
        if mode == "singlemulti":
            return EP.build_single_multi_messages(query=q)
        raise ValueError(f"esci/{mode}")

    user = row["prompt"][1]["content"]
    marker = CONTEXT_MARKER[family(task)]
    i = user.find(marker)
    if i < 0:
        raise ValueError(f"context marker {marker!r} not found in stored prompt")
    return [{"role": "system", "content": _system(task, mode, intent)},
            {"role": "user", "content": _head(task, mode, intent) + user[i:]}]


# --------------------------------------------------------------------------------------
# parsing — kept byte-identical to the published evaluators
# --------------------------------------------------------------------------------------

# --------------------------------------------------------------------------------------
# G4: a decomposition baseline with no intent taxonomy at all
# --------------------------------------------------------------------------------------
# Deliberately taxonomy-free. It asks for m queries covering *different aspects* and never names
# personalized/complementary/trending/brand-loyal (or exact/substitute/complement). Paired with
# INTENT-Q this isolates the incremental value of the explicit taxonomy from the value of simply
# issuing m queries; paired with the single-query arm it isolates path count from intent
# information. B2 (temperature sampling) is the weaker version of the same control.

_G4_SYSTEM = (
    "You generate internal retrieval descriptions for a search-and-recommendation system.\n\n"
    "Read the context below and decompose the information need into {m} DIFFERENT aspects. The "
    "aspects must be genuinely distinct — each should send the retriever to a different region of "
    "the catalogue, not paraphrase its neighbours. Cover the plausible ways this need could be "
    "satisfied, and rank them so that aspect 1 is the single most likely.\n\n"
    "A frozen dense embedding retriever encodes each description separately and ranks the "
    "catalogue by similarity, so describe the target content itself — its concrete type, "
    "attributes, entities and specifics. Do not describe the user, do not output ids, rankings or "
    "reasoning.\n\n"
    "Return only one valid JSON object inside <answer> tags."
)

_G4_TAIL = """

[OUTPUT]
Return exactly one JSON object inside <answer> tags with one field `queries`, a list of exactly {m} strings, most likely first:

<answer>
{{"queries": [{slots}]}}
</answer>"""

_G4_HEAD = """Decompose this information need into {m} different retrieval descriptions.

[TASK]
Write {m} distinct natural-language retrieval descriptions covering {m} different aspects of what this user is likely to want next. Each description should read like the target item itself: state the concrete category, type, attributes, entities and specifics to look for. Keep each one under 220 tokens, and make them clearly different from one another.
"""


def build_g4_messages(task: str, row, m: int) -> list[dict[str, str]]:
    """One generation that emits m taxonomy-free aspect queries."""
    if family(task) == "esci":
        q = ground_truth(row)["query"]
        body = f"\n[SEARCH QUERY]\n{q}\n"
    else:
        user = row["prompt"][1]["content"]
        marker = CONTEXT_MARKER[family(task)]
        i = user.find(marker)
        j = user.find("[RETRIEVAL DESCRIPTION REQUIREMENTS]")
        body = "\n" + user[i:(j if j > i else len(user))]
    ordinal = ["first", "second", "third", "fourth", "fifth", "sixth"]
    slots = ", ".join(f'"{ordinal[i] if i < len(ordinal) else str(i+1)} retrieval description"'
                      for i in range(m))
    return [{"role": "system", "content": _G4_SYSTEM.format(m=m)},
            {"role": "user", "content": _G4_HEAD.format(m=m) + body + _G4_TAIL.format(m=m, slots=slots)}]


def build_multiquery_messages(task: str, row, m: int) -> list[dict[str, str]]:
    """The G4 prompt with a line-delimited output contract instead of a nested JSON list.

    Same instructions, same taxonomy-free framing, same m — only the output shape changes. Measured
    on 64 training prompts with the base model, the JSON contract yields four well-formed queries on
    73% of generations at either temperature, while numbered lines yield 100%. Under GRPO that gap
    is fatal rather than cosmetic: a rollout that fails to emit m queries scores zero, so at 73% the
    group advantage is dominated by format noise and the arm would be judged on its JSON rather than
    on its retrieval.
    """
    msgs = build_g4_messages(task, row, m)
    sysm = msgs[0]["content"].replace(
        "Return only one valid JSON object inside <answer> tags.",
        f"Return the {m} descriptions inside <answer> tags, one per numbered line.")
    usr = msgs[1]["content"]
    i = usr.find("[OUTPUT]")
    lines = "\n".join(f"{k+1}. {o} retrieval description"
                       for k, o in enumerate(["first", "second", "third", "fourth",
                                              "fifth", "sixth"][:m]))
    usr = usr[:i] + (f"[OUTPUT]\nWrite exactly {m} descriptions inside <answer> tags, one per "
                     f"numbered line and nothing else:\n\n<answer>\n{lines}\n</answer>")
    return [{"role": "system", "content": sysm}, {"role": "user", "content": usr}]


def parse_multiquery(text: str, m: int, mx: int = 220) -> list[str]:
    """Numbered lines inside an <answer> block. Returns what was found, never padded: a caller that
    needs exactly m has to see a short list as short."""
    import re
    raw = text or ""
    s = raw.find("<answer>")
    body = raw[s + len("<answer>"):] if s >= 0 else raw
    e = body.find("</answer>")
    body = body if e < 0 else body[:e]
    out = []
    for ln in body.strip().split("\n"):
        q = re.sub(r"^\s*\d+[.)]\s*", "", ln).strip()
        if len(q) > 15:
            w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", q)
            out.append(" ".join(w[:mx]) if len(w) > mx else q)
    return out[:m]


def parse_query_list(text: str, m: int, mx: int = 220) -> list[str]:
    """Parse `{"queries": [...]}` out of an <answer> block; pad/truncate to exactly m."""
    import re
    raw = text or ""
    s = raw.find("<answer>")
    body = raw[s + len("<answer>"):] if s >= 0 else raw
    e = body.find("</answer>")
    body = body if e < 0 else body[:e]
    out: list[str] = []
    try:
        obj = json.loads(body.strip())
        if isinstance(obj, dict) and isinstance(obj.get("queries"), list):
            out = [x for x in obj["queries"] if isinstance(x, str) and x.strip()]
    except Exception:  # noqa: BLE001
        out = [x for x in re.findall(r'"((?:[^"\\]|\\.){20,})"', body)]
    trimmed = []
    for v in out[:m]:
        w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
        trimmed.append(" ".join(w[:mx]) if len(w) > mx else v.strip())
    return trimmed + [""] * (m - len(trimmed))


_CONCAT_SPANS = {
    "mind": [("[LONG-TERM CLICK HISTORY]", "[CURRENT SESSION]"),
             ("[CURRENT SESSION]", "[TRENDING CONTEXT]"),
             ("[TRENDING CONTEXT]", "[ZEITGEIST CONTEXT]"),
             ("[ZEITGEIST CONTEXT]", "[CURRENT IMPRESSION CANDIDATES]")],
    "amazon": [("[PURCHASE HISTORY]", "[RECENT PURCHASES]"),
               ("[RECENT PURCHASES]", "[TRENDING CONTEXT]"),
               ("[TRENDING CONTEXT]", "[RETRIEVAL DESCRIPTION REQUIREMENTS]")],
}


def concat_context(task: str, row, mx: int = 220) -> str:
    """The no-generation floor: the raw context blocks used directly as the query.

    Byte-identical to `scripts/eval_concat_context_baseline.py`'s extractor, so this arm stays
    comparable to the published concat-ctx numbers.
    """
    if family(task) == "esci":
        return ground_truth(row)["query"]
    user = row["prompt"][1]["content"]
    segs = []
    for a, b in _CONCAT_SPANS[family(task)]:
        i, j = user.find(a), user.find(b)
        if i >= 0 and j >= 0:
            segs.append(user[i + len(a):j].strip())
    return " ".join(" ".join(segs).split()[:mx])


def parse_query(task: str, text: str, mx: int = 220) -> str:
    """Dispatch to the *published* parser for this task.

    MIND's is strict (`<answer>` + valid JSON or nothing); Amazon's and ESCI's fall back to a
    regex. They disagree on malformed output, and a shared "improved" parser would silently
    change every published parse rate, so each task keeps its own.
    """
    import re
    raw = text or ""
    if family(task) == "mind":
        s = raw.find("<answer>")
        if s < 0:
            return ""
        s += len("<answer>")
        e = raw.find("</answer>", s)
        try:
            obj = json.loads((raw[s:] if e < 0 else raw[s:e]).strip())
        except Exception:  # noqa: BLE001
            return ""
        if not isinstance(obj, dict):
            return ""
        v = obj.get("query")
        if not isinstance(v, str) or not v.strip():
            return ""
    else:
        s = raw.find("<answer>")
        if s < 0:
            m = re.search(r'\{"query"\s*:\s*"(.*?)"', raw, re.S)
            v = m.group(1) if m else ""
        else:
            s += len("<answer>")
            e = raw.find("</answer>", s)
            b = raw[s:] if e < 0 else raw[s:e]
            try:
                v = json.loads(b.strip()).get("query", "")
            except Exception:  # noqa: BLE001
                m = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S)
                v = m.group(1) if m else ""
        if not isinstance(v, str):
            return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(w[:mx]) if len(w) > mx else v.strip()


# --------------------------------------------------------------------------------------
# retrieval side
# --------------------------------------------------------------------------------------

def query_input(task: str) -> callable:
    if family(task) == "amazon":
        from amazon_qwen_embedding import query_input as f
    elif family(task) == "mind":
        from mind_qwen_embedding import query_input as f
    else:
        from esci_qwen_embedding import query_input as f
    return f


def embedding_client(task: str):
    if family(task) == "amazon":
        from amazon_qwen_embedding import EmbeddingClient
    elif family(task) == "mind":
        from mind_qwen_embedding import EmbeddingClient
    else:
        from esci_qwen_embedding import EmbeddingClient
    return EmbeddingClient()


def load_catalog(task: str) -> tuple[np.ndarray, dict[str, int]]:
    cfg = TASKS[task]
    root = ROOT / cfg["catalog_dir"]
    ids = np.load(root / cfg["catalog_ids"], allow_pickle=False).astype(str)
    emb = np.load(root / cfg["catalog_emb"], mmap_mode="r")
    return ids, emb


_EMB_TOK = None
EMB_MAX_TOKENS = 512          # the served `--max-model-len` of the Qwen3-Embedding-4B service


def fit_to_embedder(texts: list[str], wrapped: list[str]) -> list[str]:
    """Word-trim any query whose wrapped form would exceed the embedder's context window.

    The published parsers cap a query at 220 *words*, which is usually well under 512 tokens — but
    G4's multi-aspect descriptions and B3's longer instructions can cross it, and the service
    answers HTTP 400 rather than truncating. Trimming happens **only** to strings that would
    otherwise error, so no arm that already embedded cleanly changes by a single token.
    """
    global _EMB_TOK
    if _EMB_TOK is None:
        from transformers import AutoTokenizer
        _EMB_TOK = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-4B", local_files_only=True)
    lens = [len(x) for x in _EMB_TOK(wrapped, add_special_tokens=False)["input_ids"]]
    out = list(texts)
    for i, n in enumerate(lens):
        if n <= EMB_MAX_TOKENS:
            continue
        words = out[i].split()
        # binary-search the longest word prefix that fits, then keep 8 tokens of headroom
        lo, hi = 1, len(words)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            cand = wrapped[i].replace(texts[i], " ".join(words[:mid]))
            if len(_EMB_TOK(cand, add_special_tokens=False)["input_ids"]) <= EMB_MAX_TOKENS - 8:
                lo = mid
            else:
                hi = mid - 1
        out[i] = " ".join(words[:lo])
    return out


def embed_queries(task: str, texts: list[str], batch: int = 64) -> np.ndarray:
    """Embed a list of query strings (already normalized by the client)."""
    qi = query_input(task)
    client = embedding_client(task)
    texts = fit_to_embedder(texts, [qi(t) for t in texts])
    out = []
    for s in range(0, len(texts), batch):
        chunk = texts[s:s + batch]
        out.append(np.asarray(client.embed([qi(t) for t in chunk]), dtype=np.float32))
    return np.concatenate(out, axis=0) if out else np.zeros((0, 2560), dtype=np.float32)


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------

def ndcg_from_ranks(ranks: np.ndarray, n_pos: int, k: int) -> float:
    """Binary-relevance NDCG@k given the 1-based ranks of the positives."""
    import math
    hits = ranks[ranks <= k]
    if hits.size == 0:
        return 0.0
    dcg = float(np.sum(1.0 / np.log2(hits + 1.0)))
    ideal = sum(1.0 / math.log2(i + 2.0) for i in range(min(n_pos, k)))
    return dcg / ideal if ideal > 0 else 0.0


def metrics_from_ranks(ranks: np.ndarray, n_pos: int) -> dict[str, float]:
    """The A1 metric block, computed from the positives' ranks in one fused list."""
    ranks = np.asarray(ranks, dtype=np.float64)
    return {
        "ndcg10": ndcg_from_ranks(ranks, n_pos, 10),
        "ndcg100": ndcg_from_ranks(ranks, n_pos, 100),
        "recall10": float(np.mean(ranks <= 10)),
        "recall100": float(np.mean(ranks <= 100)),
        "hr10": float(np.any(ranks <= 10)),
        "mrr": float(1.0 / ranks.min()) if ranks.size else 0.0,
    }
