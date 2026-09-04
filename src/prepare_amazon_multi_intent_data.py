"""Build Amazon Beauty multi-intent GRPO rows (4 intents, full-catalog retrieval).

For each user's chronological purchase sequence we take the last train/valid/test purchase
as the target and the prior purchases as history. Each target is labeled with any of the 4
intents whose rule fires; one row is emitted per (target, intent) — same factorization as MIND.

Intent rules (data-verified on Beauty):
  personalized  : target's cat_fine is among the user's top-K repeated history categories
  complementary : target's cat_fine is NOT in history top-K but is a high-transition follow-on
                  of the most recent purchase's cat_fine (cat->cat transition lift >= thresh)
  trending      : target's cat_fine is in the previous-week top-selling categories (7-day window)
  brand_loyalty : target's brand appears in the user's purchase history

Only targets present in the embedded retrieval pool (~44k) are kept (others can't be retrieved).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amazon_multi_intent_prompt import build_messages  # noqa: E402

INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]
# Opt-in fifth rule. The four published rules fire on only 45.2% of eligible targets (42.95% of the
# test split); of the 443,156 they drop, 426,421 have a target whose fine category never appears in
# the history. Adding that as its own intent lifts coverage to 97.9% without touching any existing
# threshold, so the published arms stay valid and this becomes a superset rather than a revision.
CATEGORY_SHIFT = "category_shift"


def render_items(rows, cap):
    """rows: list of (cat_fine, brand, title). Render newest-last, capped."""
    out = []
    for cf, br, ti in rows[-cap:]:
        br = br if br and str(br) != "nan" else "?"
        out.append(f"- {cf or '?'} | {br} | {str(ti or '')[:70]}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/processed/amazon_multi_intent")
    ap.add_argument("--history_cap", type=int, default=30)
    ap.add_argument("--recent_cap", type=int, default=3)
    ap.add_argument("--personalized_topk", type=int, default=3)
    ap.add_argument("--complementary_lift", type=float, default=2.0)
    ap.add_argument("--trending_window_days", type=int, default=7)
    ap.add_argument("--min_history", type=int, default=3)
    ap.add_argument("--max_rows_per_split", type=int, default=0)
    ap.add_argument("--with_category_shift", action="store_true",
                    help="add the fifth intent (target category absent from the whole history)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    inter = pd.read_parquet("data/processed/amazon_interactions.parquet")
    meta = pd.read_parquet("data/processed/amazon_item_meta.parquet").set_index("item_id")
    cat_fine = meta["cat_fine"].to_dict()
    brand = meta["brand"].to_dict()
    title = meta["title"].to_dict()
    pool = set(str(x) for x in np.load("data/processed/amazon_qwen3_embedding_4b/item_ids.npy", allow_pickle=True))
    print(f"pool {len(pool)}, interactions {len(inter)}", flush=True)

    inter = inter.sort_values(["user_id", "timestamp"])
    inter["day"] = pd.to_datetime(inter["dt"]).dt.normalize()

    # --- global cat->cat transition matrix (from TRAIN only, causal) ---
    trans = defaultdict(Counter)
    glob = Counter()
    train = inter[inter.split == "train"]
    for u, g in train.groupby("user_id", sort=False):
        cats = [cat_fine.get(it, "") for it in g.item_id]
        for a, b in zip(cats, cats[1:]):
            if a and b:
                trans[a][b] += 1
        for c in cats:
            if c:
                glob[c] += 1
    gtot = sum(glob.values())
    def lift(prev_cat, tgt_cat):
        n = sum(trans[prev_cat].values())
        if n == 0 or gtot == 0:
            return 0.0
        p_cond = trans[prev_cat][tgt_cat] / n
        p_base = glob[tgt_cat] / gtot
        return p_cond / p_base if p_base > 0 else 0.0

    # --- previous-week top categories per day (trending) ---
    x = inter[["item_id", "day"]].copy()
    x["cat_fine"] = x["item_id"].map(cat_fine)
    x = x.dropna(subset=["cat_fine"])
    daily = x.groupby(["day", "cat_fine"]).size().rename("cnt").unstack(fill_value=0).sort_index()
    prev_wk = daily.shift(1, fill_value=0).rolling(args.trending_window_days, min_periods=1).sum()
    def trending_top(day, k=12):
        if day not in prev_wk.index:
            return set(), "none"
        row = prev_wk.loc[day]
        top = row[row > 0].sort_values(ascending=False).head(k)
        txt = "Top previous-week categories: " + ", ".join(f"{c} ({int(v)})" for c, v in top.items()) if len(top) else "none"
        return set(top.index), txt

    rng = np.random.default_rng(args.seed)
    rows = {"train": [], "valid": [], "test": []}
    counts = Counter()
    skipped_pool = 0

    n_users = inter["user_id"].nunique()
    print(f"processing {n_users} users...", flush=True)
    for ui, (u, g) in enumerate(inter.groupby("user_id", sort=False)):
        if ui % 100000 == 0:
            print(f"  user {ui}/{n_users}", flush=True)
        items = list(g.item_id)
        splits = list(g.split)
        days = list(g.day)
        if len(items) < args.min_history + 1:
            continue
        # Leave-one-out: one target per (user, split) = the LAST purchase in each split.
        # O(N) per user (vs O(N^2) if every position were a target). Matches standard
        # sequential-rec eval and keeps the build fast.
        last_pos = {}
        for i in range(args.min_history, len(items)):
            last_pos[splits[i]] = i
        for split, i in last_pos.items():
            tgt = str(items[i])
            if tgt not in pool:
                skipped_pool += 1
                continue
            hist_items = items[:i]
            hist_cats = [cat_fine.get(it, "") for it in hist_items]
            hist_brands = set(brand.get(it, "") for it in hist_items if brand.get(it, "") and str(brand.get(it, "")) != "nan")
            top_cats = [c for c, _ in Counter([c for c in hist_cats if c]).most_common(args.personalized_topk)]
            tgt_cat = cat_fine.get(tgt, ""); tgt_brand = brand.get(tgt, "")
            prev_cat = hist_cats[-1] if hist_cats else ""
            day = days[i]

            trend_cats, trend_txt = trending_top(day)

            active = []
            if tgt_cat and tgt_cat in top_cats:
                active.append("personalized")
            if tgt_cat and tgt_cat not in set(top_cats) and prev_cat and lift(prev_cat, tgt_cat) >= args.complementary_lift:
                active.append("complementary")
            if tgt_cat and tgt_cat in trend_cats:
                active.append("trending")
            if tgt_brand and str(tgt_brand) != "nan" and tgt_brand in hist_brands:
                active.append("brand_loyalty")
            if args.with_category_shift and tgt_cat and tgt_cat not in set(c for c in hist_cats if c):
                active.append(CATEGORY_SHIFT)
            if not active:
                continue

            hist_rows = [(cat_fine.get(it, ""), brand.get(it, ""), title.get(it, "")) for it in hist_items]
            history_text = render_items(hist_rows, args.history_cap)
            recent_text = render_items(hist_rows, args.recent_cap)
            for intent in active:
                gt = {"user_id": str(u), "intent": intent, "target_item": tgt,
                      "target_cat": tgt_cat, "target_brand": str(tgt_brand)}
                rows[split].append({
                    "data_source": f"amazon_multi_intent_{intent}",
                    "prompt": build_messages(intent=intent, purchase_history=history_text,
                                             recent_purchases=recent_text, trending_context=trend_txt),
                    "ability": f"amazon_multi_intent_retrieval_{intent}",
                    "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
                    "extra_info": {"split": split, "user_id": str(u), "intent": intent,
                                   "target_item": tgt, "n_history": len(hist_items)},
                })
                counts[(split, intent)] += 1

    out_dir = Path("/home/ubuntu/Project") / args.out_dir if not args.out_dir.startswith("/") else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        if args.max_rows_per_split and len(split_rows) > args.max_rows_per_split:
            idx = rng.choice(len(split_rows), size=args.max_rows_per_split, replace=False)
            split_rows = [split_rows[i] for i in sorted(idx)]
        for si, start in enumerate(range(0, len(split_rows), 20000)):
            pd.DataFrame(split_rows[start:start + 20000]).to_parquet(out_dir / f"{split}-{si:05d}.parquet", index=False)
        print(f"{split}: {len(split_rows)} rows")
    all_intents = INTENTS + ([CATEGORY_SHIFT] if args.with_category_shift else [])
    stats = {
        "intent_counts": {f"{s}/{it}": int(counts[(s, it)]) for s in ("train", "valid", "test") for it in all_intents},
        "skipped_target_not_in_pool": int(skipped_pool),
        "history_cap": args.history_cap, "personalized_topk": args.personalized_topk,
        "complementary_lift": args.complementary_lift, "trending_window_days": args.trending_window_days,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
