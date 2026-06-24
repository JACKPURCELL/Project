"""SFT Step 2b — cold-start / session-shift labeling on JOINT rows (H2 warm-up, Option B).

PRINCIPLE (locked): construct SITUATIONS only, never encode "whom to trust." No <trust>
marker; the per-intent queries (Step 3) are built from category fields. The model infers the
regularity from the distribution; the real down-weighting decision is left to RL.

  session-shift : relabel existing joint rows whose PROFILE dominant category is disjoint
                  from the SESSION categories (taste shifting). No data fabricated.
  cold-start    : SYNTHESIZE joint rows by truncating history to the first N clicks. The next
                  clicks become SESSION; later clicks become the target (assigned to the
                  Personalized slot — the only intent grounded purely in user history). PROFILE
                  is near-empty, so a category-level query can only lean on SESSION — the
                  situation forces it, not a label.

Output: data/processed/sft_conflict_samples.parquet (joint rows tagged sample_kind).
Run: python src/build_conflict_samples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    SOURCES,
    category_counter,
    load_config,
    load_news_lookups,
    parse_history,
    ppath,
    top_categories,
)


def is_session_shift(profile_history, session_items, cat_of, min_history: int) -> bool:
    if len(profile_history) < min_history or not session_items:
        return False
    prof_top = set(top_categories(profile_history, cat_of, 1))
    sess_cats = set(c for c in (cat_of.get(n) for n in session_items) if c)
    if not prof_top or not sess_cats:
        return False
    return prof_top.isdisjoint(sess_cats)


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    cc = cfg["conflict"]
    rng = np.random.default_rng(int(cfg["seed"]))

    print("Loading inputs...")
    inputs = pd.read_parquet(ppath(paths["sft_inputs_parquet"]))
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"])).drop_duplicates("user_id")
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    lk = load_news_lookups(news_meta)
    cat_of = lk["cat_of"]
    hist_of = dict(zip(behaviors["user_id"], behaviors["history"].map(parse_history)))

    # ---- (1) Label session-shift ----
    print("Labeling session-shift rows...")
    shift_min_hist = int(cc["shift_min_history"])
    kinds = ["session_shift" if is_session_shift(list(r.profile_history), list(r.session_items),
                                                 cat_of, shift_min_hist) else "continuation"
             for r in inputs.itertuples(index=False)]
    inputs = inputs.copy()
    inputs["sample_kind"] = kinds

    # ---- (2) Synthesize cold-start joint rows ----
    print("Synthesizing cold-start rows...")
    keep_n = int(cc["coldstart_keep_first_n"])
    sess_n = int(cc["coldstart_session_n"])
    min_hist = int(cc["coldstart_min_history"])
    min_tgt = int(cc["coldstart_min_target"])
    cap = int(cc["coldstart_max_synth"])

    cand_users = [u for u, h in hist_of.items() if len(h) >= min_hist]
    rng.shuffle(cand_users)

    min_per = int(cfg["allocation"]["min_per_intent"])
    max_per = int(cfg["allocation"]["max_per_intent"])
    cs_rows = []
    for uid in cand_users:
        if len(cs_rows) >= cap:
            break
        h = hist_of[uid]
        profile_first = h[:keep_n]
        session_items = h[keep_n:keep_n + sess_n]
        later = h[keep_n + sess_n:]
        if len(session_items) < 1 or len(later) < min_tgt:
            continue
        p_target = later[:5]                       # later clicks -> personalized target
        row = {
            "impression_id": -1,
            "user_id": uid,
            "time": pd.NaT,
            "session_items": session_items,
            "profile_history": profile_first,
            "n_profile_history": len(profile_first),
            "n_session": len(session_items),
            "profile_interests": [],
            "profile_summary": "",
            "profile_nl": "",
            "context_text": "",
            **{f"target_{s}": [] for s in SOURCES},
            # cold-start serves Personalized; alloc floats with its future count, others floored
            **{f"alloc_{s}": min_per for s in SOURCES},
            "future_all": p_target,
            "n_future": len(p_target),
            "sample_kind": "cold_start",
        }
        row["target_personalized"] = p_target
        row["alloc_personalized"] = max(min_per, min(len(p_target), max_per))
        cs_rows.append(row)

    cs_df = pd.DataFrame(cs_rows, columns=inputs.columns)
    out_df = pd.concat([inputs, cs_df], ignore_index=True)
    out = ppath(paths["sft_conflict_samples_parquet"])
    out_df.to_parquet(out, index=False)

    # ---- Report ----
    print("\n" + "=" * 72)
    print("STEP 2b — CONFLICT / COLD-START (joint rows; Option B: situations only)")
    print("=" * 72)
    total = len(out_df)
    print(f"total joint rows: {total:,}  ({len(inputs):,} natural + {len(cs_df):,} synth cold-start)")
    print("\nthree-class counts & share:")
    for k in ["continuation", "session_shift", "cold_start"]:
        n = int((out_df["sample_kind"] == k).sum())
        print(f"  {k:14s} {n:>9,d}  ({n/total:6.2%})")

    print("\n" + "-" * 72)
    print("SAMPLES (verify: no <trust> marker; queries built later are category-level only)")
    print("-" * 72)
    for k in ["session_shift", "cold_start"]:
        print(f"\n### {k} (up to 8) ###")
        for r in out_df[out_df["sample_kind"] == k].head(8).itertuples(index=False):
            prof_cats = list(category_counter(r.profile_history, cat_of).most_common(3))
            sess_cats = [cat_of.get(n, "?") for n in r.session_items]
            tgt_cats = [cat_of.get(n, "?") for n in r.target_personalized]
            print(f"  user={r.user_id} | profile_top={prof_cats} | session={sess_cats} | P-target={tgt_cats}")
    print("=" * 72)


if __name__ == "__main__":
    main()
