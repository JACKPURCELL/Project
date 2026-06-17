"""SFT Step 3 — build one category-level query PER INTENT for each joint row (spec §2.1/§2.2).

For each joint (user-moment) row, construct four queries — one per intent — from the
COMMONALITY of categories, never from target titles (anti reward-hacking). Per-source field
(spec §2.2), via sft_common.build_query_for_source:
  personalized ← PROFILE categories (else session/target)
  exploratory  ← novel categories (target, else session cats outside profile)
  trending     ← TRENDING context categories (else target)
  zeitgeist    ← ZEITGEIST context categories (else target)

Every intent gets a query even with no target at that moment (the model must produce 4 each
time). The recall filter (Step 4) only validates intents that have a real target.

Output: data/processed/sft_pseudo_queries.parquet (joint rows + query_<source> columns).
Bedrock fallback (off by default) can regenerate specific sources' queries via Sonnet 4.6.

Run: python src/build_pseudo_queries.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    SOURCES,
    build_query_for_source,
    context_categories,
    load_config,
    load_news_lookups,
    ppath,
    top_categories,
)


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    pq = cfg["pseudo_query"]
    top_n = int(pq["combine_top_n_cats"])
    variety = bool(pq.get("variety", True))

    conflict = ppath(paths["sft_conflict_samples_parquet"])
    in_path = conflict if conflict.exists() else ppath(paths["sft_inputs_parquet"])
    print(f"Loading {in_path} ...")
    df = pd.read_parquet(in_path)
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    lk = load_news_lookups(news_meta)
    cat_of, sub_of, title_of = lk["cat_of"], lk["sub_of"], lk["title_of"]

    print(f"building 4 queries x {len(df):,} joint rows...")
    cols = {f"query_{s}": [] for s in SOURCES}
    for r in df.itertuples(index=False):
        profile_cats = top_categories(list(r.profile_history), cat_of, top_n)
        session_cats = top_categories(list(r.session_items), cat_of, top_n)
        ctx_cats = context_categories(getattr(r, "context_text", "") or "", top_n)
        vkey = (hash((r.user_id, r.impression_id)) & 0x7FFFFFFF)
        for s in SOURCES:
            tgt_cats = top_categories(list(getattr(r, f"target_{s}")), cat_of, top_n)
            q = build_query_for_source(
                s, profile_cats=profile_cats, target_cats=tgt_cats, context_cats=ctx_cats,
                session_cats=session_cats, top_n=top_n, variety_key=vkey, variety=variety,
            )
            cols[f"query_{s}"].append(q)
    for c, v in cols.items():
        df[c] = v

    out = ppath(paths["sft_pseudo_queries_parquet"])
    df.to_parquet(out, index=False)

    # ---- Report ----
    print("\n" + "=" * 72)
    print("STEP 3 — PER-INTENT PSEUDO-QUERIES (joint)")
    print("=" * 72)
    print(f"rows: {len(df):,} (each has 4 queries) -> {out}")

    # leakage check (category vocab excluded), only meaningful if any title words slip in
    from sft_common import CAT_PHRASE, TEMPLATES  # noqa: E402
    cat_vocab = set()
    for phrase in list(CAT_PHRASE.values()):
        for w in phrase.split():
            cat_vocab.add("".join(ch for ch in w.lower() if ch.isalnum()))
    for tlist in TEMPLATES.values():
        for t in tlist:
            for w in t.replace("{topic}", "").split():
                cat_vocab.add("".join(ch for ch in w.lower() if ch.isalnum()))

    def leaks(query, tgt_ids) -> bool:
        qs = set("".join(ch for ch in w if ch.isalnum()) for w in query.lower().split()) - cat_vocab
        for nid in list(tgt_ids)[:5]:
            for w in (title_of.get(nid) or "").lower().split():
                w = "".join(ch for ch in w if ch.isalnum())
                if len(w) > 4 and w in qs:
                    return True
        return False

    sample = df.head(5000)
    leak = 0
    for r in sample.itertuples(index=False):
        for s in SOURCES:
            if leaks(getattr(r, f"query_{s}"), getattr(r, f"target_{s}")):
                leak += 1
                break
    print(f"title-token leakage (first 5k rows, cat-vocab excluded): {leak/max(1,len(sample)):.2%} (want ~0)")

    # show 6 joint rows fully
    print("\n6 sample joint rows (4 queries each):")
    for r in df.head(6).itertuples(index=False):
        print(f"\n  user={r.user_id} kind={r.sample_kind}")
        for s in SOURCES:
            tc = [cat_of.get(n, "?") for n in list(getattr(r, f"target_{s}"))[:3]]
            has = "✓target" if tc else "·no-target"
            print(f"    {s:13s} [{has}] {tc if tc else ''} -> \"{getattr(r, f'query_{s}')}\"")
    print("=" * 72)


if __name__ == "__main__":
    main()
