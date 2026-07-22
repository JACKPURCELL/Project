"""Recompute ONLY the exploratory_target column under the 'adjacent, not core' window
(category in history rank 3..8: not top-3, within top-8), leaving all other columns of
the targets artifact untouched. Writes a new targets parquet.

Uses raw behaviors + news_meta (same inputs build_targets uses) but does not run the
stale-path build_targets.py. Personalized/Trending/Zeitgeist targets are copied verbatim.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from sft_common import parse_history, parse_impressions, ppath, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-targets", default="data/processed/targets_causal_zeitgeist.parquet")
    ap.add_argument("--out-targets", default="data/processed/targets_causal_zeitgeist_explore_adj.parquet")
    ap.add_argument("--lo", type=int, default=3, help="exclusive lower rank (not in top-lo)")
    ap.add_argument("--hi", type=int, default=8, help="inclusive upper rank (within top-hi)")
    args = ap.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"]))
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    cat_of = dict(zip(news_meta["news_id"].astype(str), news_meta["category"].astype(str)))

    targets = pd.read_parquet(ppath(args.in_targets))
    print(f"targets rows: {len(targets)}")

    # recompute exploratory target + applicability per impression
    new_expl = {}
    new_applic = {}
    scanned = 0
    for row in behaviors.itertuples(index=False):
        imp = int(row.impression_id)
        hist = [h for h in parse_history(row.history)]
        hist_cats = [cat_of.get(str(nid)) for nid in hist]
        hist_cats = [c for c in hist_cats if c]
        if not hist_cats:
            new_expl[imp] = []
            new_applic[imp] = False
            continue
        ranked = [c for c, _ in Counter(hist_cats).most_common()]
        rank_of = {c: i + 1 for i, c in enumerate(ranked)}
        # applicable only if the user has enough distinct categories to define the band
        applicable = len(ranked) >= args.lo + 1
        clicked = [str(nid) for nid, lab in parse_impressions(row.impressions) if int(lab) == 1]
        tg = []
        for c in clicked:
            cat = cat_of.get(c)
            if cat is None:
                continue
            r = rank_of.get(cat, 10**9)  # unseen category = far outside -> excluded from band
            if args.lo < r <= args.hi:
                tg.append(c)
        new_expl[imp] = tg
        new_applic[imp] = applicable
        scanned += 1

    old_counts = targets["exploratory_target"].map(lambda v: len(v) if hasattr(v, "__len__") else 0)
    targets["exploratory_target"] = targets["impression_id"].map(
        lambda i: new_expl.get(int(i), [])
    )
    if "exploratory_applicable" in targets.columns:
        targets["exploratory_applicable"] = targets["impression_id"].map(
            lambda i: new_applic.get(int(i), False)
        )
    new_counts = targets["exploratory_target"].map(len)

    print(f"scanned {scanned} behaviors")
    print(f"exploratory rows with >=1 target: old={int((old_counts>0).sum())} new={int((new_counts>0).sum())}")
    print(f"total exploratory targets: old={int(old_counts.sum())} new={int(new_counts.sum())}")

    out = ppath(args.out_targets)
    targets.to_parquet(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
