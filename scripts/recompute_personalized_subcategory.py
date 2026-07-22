"""Recompute ONLY the personalized_target column using SUBCATEGORY (not category).

New definition: a clicked candidate is Personalized iff its subcategory appears >=MIN_FREQ
times in the user's long-term history subcategories. Everything else in the targets file
(trending/exploratory/zeitgeist and their applicable flags) is preserved unchanged.

Output: data/processed/targets_causal_zeitgeist_explore_session_subcat.parquet
"""
import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
import sys
sys.path.insert(0, "/home/ubuntu/Project/src")
from sft_common import parse_history, parse_impressions, ppath, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-freq", type=int, default=3)
    ap.add_argument("--in", dest="inp", default="data/processed/targets_causal_zeitgeist_explore_session.parquet")
    ap.add_argument("--out", default="data/processed/targets_causal_zeitgeist_explore_session_subcat.parquet")
    args = ap.parse_args()

    cfg = load_config()
    news = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"])).set_index("news_id")
    sub_of = news["subcategory"].to_dict()
    beh = pd.read_parquet(ppath(cfg["paths"]["behaviors_parquet"])).set_index("impression_id")

    t = pd.read_parquet(args.inp)
    print(f"targets rows: {len(t)}", flush=True)

    new_pers, new_applic, top_sub_col = [], [], []
    old_cnt = new_cnt = 0
    for row in t.itertuples(index=False):
        imp = int(row.impression_id)
        old_cnt += len(row.personalized_target) if row.personalized_target is not None else 0
        if imp not in beh.index:
            new_pers.append(np.array([], dtype=object)); new_applic.append(False); top_sub_col.append(np.array([],dtype=object)); continue
        raw = beh.loc[imp]; raw = raw.iloc[0] if isinstance(raw, pd.DataFrame) else raw
        hist = [h for h in parse_history(raw["history"]) if h]
        subc = Counter(sub_of.get(h, "") for h in hist if sub_of.get(h, ""))
        # high-freq subcategories: appear >= min_freq times
        hi_sub = {s for s, c in subc.items() if c >= args.min_freq}
        # candidates that were clicked, whose subcategory is a high-freq history subcategory
        clicked = [str(n) for n, l in parse_impressions(raw["impressions"]) if l == 1]
        pers = [c for c in clicked if sub_of.get(c, "") in hi_sub]
        new_pers.append(np.array(pers, dtype=object))
        new_applic.append(bool(hi_sub))
        top_sub_col.append(np.array(sorted(hi_sub), dtype=object))
        new_cnt += len(pers)

    t = t.copy()
    t["personalized_target"] = new_pers
    t["personalized_applicable"] = new_applic
    t["hifreq_subcat"] = top_sub_col
    t.to_parquet(ppath(args.out), index=False)
    print(f"old personalized clicks: {old_cnt} | new (subcat>={args.min_freq}): {new_cnt}")
    print(f"rows with personalized applicable: {sum(new_applic)} ({np.mean(new_applic)*100:.0f}%)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
