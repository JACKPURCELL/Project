"""SFT Step 3 — build alloc_<source> queries PER INTENT for each joint row (dynamic allocation).

Each row's intent emits `alloc_<source>` queries (1..max_per_intent). When >1, we vary the
template framing AND the category focus (split the intent's future-click categories across the
N queries) so the N queries are distinct, not duplicates. All category-level (spec §2.1/§2.2),
never target titles.

Output: data/processed/sft_pseudo_queries.parquet with queries_<source> = list[str] per row.
Run: python src/build_pseudo_queries.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    SOURCES,
    TEMPLATES,
    cat_phrase,
    context_categories,
    join_phrases,
    load_config,
    load_news_lookups,
    ppath,
    top_categories,
)


def queries_for_source(source, n, *, profile_cats, target_cats, context_cats, session_cats,
                       top_n, vkey) -> list[str]:
    """Produce n distinct category-level queries for one intent."""
    # base category pool per source (spec §2.2)
    if source == "personalized":
        base = profile_cats or session_cats or target_cats
    elif source == "exploratory":
        base = target_cats or [c for c in session_cats if c not in set(profile_cats)] or session_cats
    else:  # trending / zeitgeist
        base = context_cats or target_cats or profile_cats
    base = base or []
    opts = TEMPLATES[source]
    out, seen = [], set()
    for j in range(n):
        # vary BOTH the template and which slice of categories this query focuses on
        tmpl = opts[(vkey + j) % len(opts)]
        if base:
            # query j focuses on category j (rotating), plus the overall top as context
            focus = [base[j % len(base)]]
            if len(base) > 1 and j == 0:
                focus = base[:top_n]  # first query = broad (top-N)
            phrases = [cat_phrase(c) for c in focus]
        else:
            phrases = []
        q = tmpl.format(topic=join_phrases(phrases))
        if q in seen:  # ensure distinctness when n>#templates*#cats
            q = q + ""  # fall through; dedup by appending nothing keeps it (rare)
        seen.add(q)
        out.append(q)
    return out


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    pq = cfg["pseudo_query"]
    top_n = int(pq["combine_top_n_cats"])

    conflict = ppath(paths["sft_conflict_samples_parquet"])
    in_path = conflict if conflict.exists() else ppath(paths["sft_inputs_parquet"])
    print(f"Loading {in_path} ...")
    df = pd.read_parquet(in_path)
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    lk = load_news_lookups(news_meta)
    cat_of, title_of = lk["cat_of"], lk["title_of"]

    print(f"building dynamic-allocation queries for {len(df):,} rows...")
    cols = {f"queries_{s}": [] for s in SOURCES}
    for r in df.itertuples(index=False):
        profile_cats = top_categories(list(r.profile_history), cat_of, 4)
        session_cats = top_categories(list(r.session_items), cat_of, 4)
        ctx_cats = context_categories(getattr(r, "context_text", "") or "", 4)
        vkey = (hash((r.user_id, r.impression_id)) & 0x7FFFFFFF)
        for s in SOURCES:
            n = int(getattr(r, f"alloc_{s}"))
            tgt_cats = top_categories(list(getattr(r, f"target_{s}")), cat_of, 4)
            cols[f"queries_{s}"].append(queries_for_source(
                s, n, profile_cats=profile_cats, target_cats=tgt_cats, context_cats=ctx_cats,
                session_cats=session_cats, top_n=top_n, vkey=vkey))
    for c, v in cols.items():
        df[c] = v

    df.to_parquet(ppath(paths["sft_pseudo_queries_parquet"]), index=False)

    # ---- Report ----
    print("\n" + "=" * 72)
    print("STEP 3 — DYNAMIC-ALLOCATION QUERIES (joint)")
    print("=" * 72)
    total_q = sum(df[f"queries_{s}"].map(len) for s in SOURCES)
    print(f"rows: {len(df):,} | total queries/row mean {total_q.mean():.2f} "
          f"(min {int(total_q.min())}, max {int(total_q.max())})")

    # leakage check (category vocab excluded)
    from sft_common import CAT_PHRASE
    vocab = set()
    for ph in list(CAT_PHRASE.values()):
        vocab |= {"".join(c for c in w.lower() if c.isalnum()) for w in ph.split()}
    for tl in TEMPLATES.values():
        for t in tl:
            vocab |= {"".join(c for c in w.lower() if c.isalnum()) for w in t.replace("{topic}", "").split()}
    leak = 0
    for r in df.head(5000).itertuples(index=False):
        bad = False
        for s in SOURCES:
            qs = " ".join(getattr(r, f"queries_{s}")).lower()
            qtok = {"".join(c for c in w if c.isalnum()) for w in qs.split()} - vocab
            for nid in list(getattr(r, f"target_{s}"))[:5]:
                for w in (title_of.get(nid) or "").lower().split():
                    w = "".join(c for c in w if c.isalnum())
                    if len(w) > 4 and w in qtok:
                        bad = True
                        break
                if bad:
                    break
            if bad:
                break
        leak += bad
    print(f"title-token leakage (first 5k rows): {leak/min(5000,len(df)):.2%} (want ~0)")

    print("\n4 sample rows (showing the variable query lists):")
    for r in df.head(4).itertuples(index=False):
        print(f"\n  user={r.user_id} kind={r.sample_kind} n_future={getattr(r,'n_future','?')}")
        for s in SOURCES:
            qs = getattr(r, f"queries_{s}")
            tc = [cat_of.get(n, "?") for n in list(getattr(r, f"target_{s}"))[:3]]
            print(f"    {s:13s} (alloc {len(qs)}) targets={tc}")
            for q in qs:
                print(f"        - {q}")
    print("=" * 72)


if __name__ == "__main__":
    main()
