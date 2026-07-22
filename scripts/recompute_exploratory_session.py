"""Recompute ONLY the exploratory_target column under the Session-Exploration definition:
a clicked target qualifies if its category is NOT in the user's long-term-history top-5
AND its category IS among the current-session (last N clicks) categories.

Mirrors scripts/diagnose_session_exploration.py `cat` variant, which validated:
session percentile 0.637 (learnable), history percentile 0.503 (genuine exploration,
not Personalized), Personalized overlap 0.

All other columns (personalized/trending/zeitgeist targets, applicability) are copied
verbatim. Long-term vs session split matches the data-prep default (session = last 3).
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
    ap.add_argument("--out-targets", default="data/processed/targets_causal_zeitgeist_explore_session.parquet")
    ap.add_argument("--session-clicks", type=int, default=3)
    ap.add_argument("--history-top", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"]))
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    cat_of = dict(zip(news_meta["news_id"].astype(str), news_meta["category"].astype(str)))

    targets = pd.read_parquet(ppath(args.in_targets))
    print(f"targets rows: {len(targets)}")

    new_expl, new_applic = {}, {}
    scanned = 0
    for row in behaviors.itertuples(index=False):
        imp = int(row.impression_id)
        hist_all = [str(h) for h in parse_history(row.history)]
        # need enough history to have both a long-term part and a session part
        if len(hist_all) < args.session_clicks + 1:
            new_expl[imp] = []
            new_applic[imp] = False
            continue
        session_ids = hist_all[-args.session_clicks:]
        lt_ids = hist_all[:-args.session_clicks]
        lt_cats = [cat_of.get(n) for n in lt_ids]
        lt_cats = [c for c in lt_cats if c]
        if not lt_cats:
            new_expl[imp] = []
            new_applic[imp] = False
            continue
        top5 = set(c for c, _ in Counter(lt_cats).most_common(args.history_top))
        session_cats = {cat_of.get(n) for n in session_ids if cat_of.get(n)}
        # applicable if the user has a session AND session introduces a category outside top5
        applicable = bool(session_cats - top5)
        new_applic[imp] = applicable

        clicked = [str(n) for n, lab in parse_impressions(row.impressions) if int(lab) == 1]
        tg = []
        for c in clicked:
            cat = cat_of.get(c)
            if cat is None:
                continue
            if cat not in top5 and cat in session_cats:
                tg.append(c)
        new_expl[imp] = tg
        scanned += 1

    old_counts = targets["exploratory_target"].map(lambda v: len(v) if hasattr(v, "__len__") else 0)
    targets["exploratory_target"] = targets["impression_id"].map(lambda i: new_expl.get(int(i), []))
    if "exploratory_applicable" in targets.columns:
        targets["exploratory_applicable"] = targets["impression_id"].map(lambda i: new_applic.get(int(i), False))
    new_counts = targets["exploratory_target"].map(len)

    print(f"scanned {scanned} behaviors")
    print(f"exploratory rows w/ >=1 target: old={int((old_counts>0).sum())} new={int((new_counts>0).sum())}")
    print(f"total exploratory targets: old={int(old_counts.sum())} new={int(new_counts.sum())}")

    out = ppath(args.out_targets)
    targets.to_parquet(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
