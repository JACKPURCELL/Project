"""The test rows the published build silently drops: eligible targets where no intent rule fires.

`prepare_amazon_multi_intent_data.py` ends its rule block with `if not active: continue`, so 54.8%
of eligible leave-one-out targets (443,156 of 809,256; 42.95% coverage on the test split) never
enter the dataset. Every published number therefore describes the rule-firing subset only — and
because all four rules read the *target's* category or brand, that subset is itself defined by the
held-out answer, so it cannot be identified at inference time.

This emits the complement for the test split so the arms can be scored on it. The rules, the
history rendering and the prompt construction are copied verbatim from the published builder; only
the filter is inverted. `intent` is recorded as "none": there is no gold lane, so only the
label-free fused protocol is defined on these rows — oracle routing is not.

The stored prompt is built under one intent purely to carry the context block. That is safe because
`common.build_messages` regenerates the intent-carrying head and system prompt per lane and reuses
only the text from the context marker onward.
"""
from __future__ import annotations

import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, "/home/ubuntu/Project/src")
from amazon_multi_intent_prompt import build_messages  # noqa: E402
from prepare_amazon_multi_intent_data import render_items  # noqa: E402

INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/processed/amazon_nointent")
    ap.add_argument("--splits", default="test")
    ap.add_argument("--history_cap", type=int, default=30)
    ap.add_argument("--recent_cap", type=int, default=3)
    ap.add_argument("--personalized_topk", type=int, default=3)
    ap.add_argument("--complementary_lift", type=float, default=2.0)
    ap.add_argument("--trending_window_days", type=int, default=7)
    ap.add_argument("--min_history", type=int, default=3)
    args = ap.parse_args()
    want = set(args.splits.split(","))

    inter = pd.read_parquet("data/processed/amazon_interactions.parquet")
    meta = pd.read_parquet("data/processed/amazon_item_meta.parquet").set_index("item_id")
    cat_fine, brand, title = meta["cat_fine"].to_dict(), meta["brand"].to_dict(), meta["title"].to_dict()
    pool = set(str(x) for x in np.load("data/processed/amazon_qwen3_embedding_4b/item_ids.npy",
                                       allow_pickle=True))
    inter = inter.sort_values(["user_id", "timestamp"])
    inter["day"] = pd.to_datetime(inter["dt"]).dt.normalize()

    trans, glob = defaultdict(Counter), Counter()
    for u, g in inter[inter.split == "train"].groupby("user_id", sort=False):
        cats = [cat_fine.get(it, "") for it in g.item_id]
        for a, b in zip(cats, cats[1:]):
            if a and b: trans[a][b] += 1
        for c in cats:
            if c: glob[c] += 1
    gtot = sum(glob.values())
    def lift(p, t):
        n = sum(trans[p].values())
        if n == 0 or gtot == 0: return 0.0
        pb = glob[t] / gtot
        return (trans[p][t] / n) / pb if pb > 0 else 0.0

    x = inter[["item_id", "day"]].copy(); x["cat_fine"] = x["item_id"].map(cat_fine)
    x = x.dropna(subset=["cat_fine"])
    daily = x.groupby(["day", "cat_fine"]).size().rename("cnt").unstack(fill_value=0).sort_index()
    prev_wk = daily.shift(1, fill_value=0).rolling(args.trending_window_days, min_periods=1).sum()
    def trending_top(day, k=12):
        if day not in prev_wk.index: return set(), "none"
        row = prev_wk.loc[day]
        top = row[row > 0].sort_values(ascending=False).head(k)
        txt = ("Top previous-week categories: "
               + ", ".join(f"{c} ({int(v)})" for c, v in top.items())) if len(top) else "none"
        return set(top.index), txt

    rows = {s: [] for s in want}
    n_shift = 0
    for u, g in inter.groupby("user_id", sort=False):
        items, splits, days = list(g.item_id), list(g.split), list(g.day)
        if len(items) < args.min_history + 1: continue
        last_pos = {}
        for i in range(args.min_history, len(items)): last_pos[splits[i]] = i
        for split, i in last_pos.items():
            if split not in want: continue
            tgt = str(items[i])
            if tgt not in pool: continue
            hist_items = items[:i]
            hist_cats = [cat_fine.get(it, "") for it in hist_items]
            hist_brands = set(brand.get(it, "") for it in hist_items
                              if brand.get(it, "") and str(brand.get(it, "")) != "nan")
            top_cats = [c for c, _ in Counter([c for c in hist_cats if c]).most_common(args.personalized_topk)]
            tgt_cat, tgt_brand = cat_fine.get(tgt, ""), brand.get(tgt, "")
            prev_cat = hist_cats[-1] if hist_cats else ""
            trend_cats, trend_txt = trending_top(days[i])

            active = []
            if tgt_cat and tgt_cat in top_cats: active.append("personalized")
            if tgt_cat and tgt_cat not in set(top_cats) and prev_cat and lift(prev_cat, tgt_cat) >= args.complementary_lift:
                active.append("complementary")
            if tgt_cat and tgt_cat in trend_cats: active.append("trending")
            if tgt_brand and str(tgt_brand) != "nan" and tgt_brand in hist_brands:
                active.append("brand_loyalty")
            if active:           # inverted: the published build keeps these and drops the rest
                continue

            hist_rows = [(cat_fine.get(it, ""), brand.get(it, ""), title.get(it, "")) for it in hist_items]
            history_text = render_items(hist_rows, args.history_cap)
            recent_text = render_items(hist_rows, args.recent_cap)
            # "category_shift" records whether the fifth candidate rule would have fired here.
            shift = bool(tgt_cat and tgt_cat not in set(c for c in hist_cats if c))
            n_shift += shift
            gt = {"user_id": str(u), "intent": "none", "target_item": tgt,
                  "target_cat": tgt_cat, "target_brand": str(tgt_brand)}
            rows[split].append({
                "data_source": "amazon_nointent",
                "prompt": build_messages(intent="personalized", purchase_history=history_text,
                                         recent_purchases=recent_text, trending_context=trend_txt),
                "ability": "amazon_multi_intent_retrieval_none",
                "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
                "extra_info": {"split": split, "user_id": str(u), "intent": "none",
                               "target_item": tgt, "n_history": len(hist_items),
                               "category_shift": shift},
            })

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for split, srows in rows.items():
        for si, start in enumerate(range(0, len(srows), 20000)):
            pd.DataFrame(srows[start:start + 20000]).to_parquet(out / f"{split}-{si:05d}.parquet", index=False)
        print(f"{split}: {len(srows)} rows")
    stats = {"rows": {s: len(r) for s, r in rows.items()},
             "category_shift_rows": n_shift,
             "note": "complement of the published rule-firing set; intent='none'"}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
