"""Step 5-LLM — assemble the LLM-generated queries into verl SFT parquet (chat `messages`).

verl's SFT trainer (v0.9) reads a parquet with a `messages` column = list of
{"role","content"} dicts, and computes loss only on assistant turns. We use Plan A: ONE
training row per (moment, intent, div) — so each row teaches "given PROFILE/SESSION/CONTEXT +
this INTENT + this DIV, produce this one query".

Inputs:
  - data/processed/cache/llm_queries.jsonl  (status=ok moments; queries[source][div])
  - data/processed/sft_conflict_samples.parquet  (PROFILE/SESSION/CONTEXT per impression)

Output (config paths):
  - sft_verl_train.parquet / sft_verl_val.parquet  — split BY USER (no leakage).
Each row: {messages:[{system},{user},{assistant}], source, div, impression_id, user_id, sample_kind}.

Run: python src/assemble_sft_verl.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    DIVS,
    INTENT_LABEL,
    SOURCES,
    _LEGACY_DIV,
    canon_div,
    join_contexts,
    load_config,
    load_news_lookups,
    ppath,
    render_profile,
    render_session,
)

SYSTEM_PROMPT = (
    "You are an internal retrieval-query generator for a news recommendation system. Given a reader's PROFILE, "
    "recent SESSION, current CONTEXT (trending topics and breaking events), a target INTENT, "
    "and a diversity level DIV, output ONE internal retrieval query.\n\n"
    "The query is NOT shown to users. It is used by BM25 / dense / hybrid retrievers to match "
    "news documents rendered as category + subcategory + title + abstract + entity labels. "
    "It may be a compact keyword/entity/category string, a long information-rich phrase, or "
    "a natural-language fragment.\n\n"
    "Intents:\n"
    "- Personalized: match the reader's long-standing taste.\n"
    "- Exploratory: reach OUTSIDE their usual topics.\n"
    "- Trending: what is broadly popular right now.\n"
    "- Zeitgeist: major current events happening now.\n\n"
    "DIV controls specificity: high = broad (category level), medium = medium (sub-topic), "
    "low = focused (specific niche, entity set, or named current event). Use only input-side "
    "PROFILE/SESSION/CONTEXT information; never invent target-only facts. Output only the query, nothing else."
)


def load_teacher_queries(cfg) -> dict:
    """Load the active teacher's pseudo-labels into a UNIFORM structure:
        {impression_id: {source: {div: [query, ...]}}}
    so the assembler is generator-agnostic. Which teacher is active is set by
    cfg['teacher_generator'] ("target" default | "input").

    - "input"  (gen_llm_queries.py): one query per (source, div) -> single-element lists.
    - "target" (gen_llm_queries_target.py): per-news, multi-intent. A news tagged N intents
      contributes its div query to each of those intents -> a (source, div) can hold SEVERAL
      queries (one per clicked news of that intent). No floor: a source with no clicked news
      in next-5 simply has no entry (that intent gets no training row for this moment)."""
    which = cfg.get("teacher_generator", "target")
    if which == "input":
        block = cfg["llm_query"]
        ver = block["gen_version"]
        out = {}
        for line in open(ppath(block["cache_jsonl"])):
            o = json.loads(line)
            if o.get("status") == "ok" and o.get("gen_version") == ver:
                # normalize div keys (legacy numeric -> word) so old + new caches both load
                q = {s: {canon_div(d): v for d, v in o["queries"][s].items()} for s in SOURCES}
                out[o["impression_id"]] = {s: {d: [q[s][d]] for d in DIVS} for s in SOURCES}
        return out
    if which == "target":
        block = cfg["llm_query_target"]
        ver = block["gen_version"]
        out = {}
        for line in open(ppath(block["cache_jsonl"])):
            o = json.loads(line)
            if o.get("status") != "ok" or o.get("gen_version") != ver:
                continue
            per = {s: {d: [] for d in DIVS} for s in SOURCES}
            for nw in o["news"]:
                # normalize div keys (legacy numeric -> word) so t1 + t2 caches both load
                qd = {canon_div(k): nw[k] for k in (list(_LEGACY_DIV) + DIVS) if k in nw}
                for s in nw["intents"]:
                    for d in DIVS:
                        per[s][d].append(qd[d])
            out[o["impression_id"]] = per
        return out
    raise ValueError(f"unknown teacher_generator: {which!r} (expected 'target' or 'input')")


def build_user_turn(profile_text, session_text, context_text, source, div) -> str:
    ctx = (context_text or "").strip() or "none"
    return (
        f"[PROFILE]\n{profile_text}\n\n"
        f"[SESSION]\n{session_text}\n\n"
        f"[CONTEXT]\n{ctx}\n\n"
        f"[INTENT] {INTENT_LABEL[source]}\n"
        f"[DIV] {div}"
    )


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    render_mode = cfg["profile"]["render"]
    rng = np.random.default_rng(int(cfg["seed"]))

    # LLM queries (ok only), normalized to {imp: {source: {div: [query,...]}}}
    which = cfg.get("teacher_generator", "target")
    llmq = load_teacher_queries(cfg)
    print(f"teacher generator = {which!r}; LLM ok moments: {len(llmq):,}")

    df = pd.read_parquet(ppath(paths["sft_conflict_samples_parquet"]))
    df = df[df.impression_id.isin(llmq)].drop_duplicates("impression_id")
    nm = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    lk = load_news_lookups(nm)
    title_of, cat_of = lk["title_of"], lk["cat_of"]

    rows = []
    for r in df.itertuples(index=False):
        prof = {"interests": getattr(r, "profile_interests", []),
                "profile_summary": getattr(r, "profile_summary", ""),
                "profile_nl": getattr(r, "profile_nl", "")}
        profile_text = render_profile(prof, render_mode)
        session_text = render_session(list(r.session_items), title_of, cat_of)
        context_text = getattr(r, "context_text", "") or ""
        q = llmq[r.impression_id]
        for s in SOURCES:
            for d in DIVS:
                user = build_user_turn(profile_text, session_text, context_text, s, d)
                for query in q[s][d]:   # 1 query (input teacher) or several (target teacher)
                    rows.append({
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user},
                            {"role": "assistant", "content": query},
                        ],
                        "source": s, "div": d,
                        "impression_id": int(r.impression_id), "user_id": r.user_id,
                        "sample_kind": getattr(r, "sample_kind", "continuation"),
                    })

    out = pd.DataFrame(rows)
    print(f"total training rows (moment x 4 intents x 3 div): {len(out):,}")

    # split BY USER (no leakage): train / val / test. A user's 12 rows stay together.
    users = sorted(out["user_id"].unique().tolist())  # sort for determinism, then shuffle
    rng.shuffle(users)
    val_frac = float(cfg["sft_verl"].get("val_user_frac", 0.05))
    test_frac = float(cfg["sft_verl"].get("test_user_frac", 0.10))
    n = len(users)
    n_val = max(1, int(n * val_frac))
    n_test = max(1, int(n * test_frac))
    val_users = set(users[:n_val])
    test_users = set(users[n_val:n_val + n_test])
    train_users = set(users[n_val + n_test:])
    val = out[out.user_id.isin(val_users)].reset_index(drop=True)
    test = out[out.user_id.isin(test_users)].reset_index(drop=True)
    train = out[out.user_id.isin(train_users)].reset_index(drop=True)

    train_path = ppath(cfg["sft_verl"]["train_parquet"])
    val_path = ppath(cfg["sft_verl"]["val_parquet"])
    test_path = ppath(cfg["sft_verl"]["test_parquet"])
    train_path.parent.mkdir(parents=True, exist_ok=True)
    train.to_parquet(train_path, index=False)
    val.to_parquet(val_path, index=False)
    test.to_parquet(test_path, index=False)

    # ---- report ----
    print("\n" + "=" * 64)
    print("STEP 5-LLM — verl SFT parquet (train / val / test, split by user)")
    print("=" * 64)
    print(f"train: {len(train):,} rows ({train.user_id.nunique():,} users) -> {train_path.name}")
    print(f"val:   {len(val):,} rows ({val.user_id.nunique():,} users) -> {val_path.name}")
    print(f"test:  {len(test):,} rows ({test.user_id.nunique():,} users) -> {test_path.name}  [held out, report only]")
    print(f"\nrows per source: {out.source.value_counts().to_dict()}")
    print(f"rows per div: {out['div'].value_counts().to_dict()}")
    print(f"sample_kind: {out.sample_kind.value_counts().to_dict()}")
    print("\n--- one row's messages ---")
    ex = train.iloc[0]
    for m in ex["messages"]:
        c = m["content"]
        print(f"\n[{m['role'].upper()}]\n{c[:500]}{' ...' if len(c) > 500 else ''}")
    print(f"\n(source={ex['source']}, div={ex['div']})")


if __name__ == "__main__":
    main()
