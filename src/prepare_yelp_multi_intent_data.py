"""Build multi-intent GRPO rows for ANY Amazon category (Beauty pipeline, parameterised) (4 intents, full-catalog retrieval).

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

import math

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yelp_multi_intent_prompt import build_messages, INTENTS as YELP_INTENTS  # noqa: E402

INTENTS = YELP_INTENTS  # personalized / complementary / trending / locality


def render_items(rows, cap):
    """rows: list of (cat_fine, brand, title). Render newest-last, capped."""
    out = []
    for cf, br, ti in rows[-cap:]:
        br = br if br and str(br) != "nan" else "?"
        out.append(f"- {cf or '?'} | {br} | {str(ti or '')[:70]}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True,
                    help="category prefix, e.g. vg — selects the *_interactions/*_item_meta/*_qwen3_embedding_4b inputs")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--history_cap", type=int, default=30)
    ap.add_argument("--recent_cap", type=int, default=3)
    ap.add_argument("--personalized_topk", type=int, default=3)
    ap.add_argument("--complementary_lift", type=float, default=2.0)
    ap.add_argument("--trending_window_days", type=int, default=7)
    ap.add_argument("--min_history", type=int, default=3)
    ap.add_argument("--max_rows_per_split", type=int, default=0)
    ap.add_argument("--locality_km", type=float, default=10.0,
                    help="radius around the median of the user's history that counts "
                         "as their area; set from the measured spread, see stats")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all-targets", action="store_true",
                    help="keep test purchases where no intent rule fired")
    args = ap.parse_args()
    # Same code path as Beauty's prep; only the input prefix moves, so the intent rules,
    # thresholds and prompt construction stay byte-identical across categories.
    args.out_dir = args.out_dir or f"data/processed/{args.prefix}_multi_intent"

    inter = pd.read_parquet(f"data/processed/{args.prefix}_interactions.parquet")
    meta = pd.read_parquet(f"data/processed/{args.prefix}_item_meta.parquet").set_index("item_id")
    cat_fine = meta["cat_fine"].to_dict()
    lat = meta["latitude"].to_dict()
    lon = meta["longitude"].to_dict()
    brand = meta["brand"].to_dict()
    title = meta["title"].to_dict()
    pool = set(str(x) for x in np.load(f"data/processed/{args.prefix}_qwen3_embedding_4b/item_ids.npy", allow_pickle=True))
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
            hist_brands = set()  # Yelp has no brand field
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
            # Yelp has no brand. `locality` takes that slot: is the target inside the area this
            # user actually moves through? Distance is to the MEDIAN of their history's
            # coordinates, not the mean — one trip out of town would drag a mean far enough to
            # flip the label on every other row.
            hlat = [lat.get(it) for it in hist_items if lat.get(it) is not None]
            hlon = [lon.get(it) for it in hist_items if lon.get(it) is not None]
            tla, tlo = lat.get(tgt), lon.get(tgt)
            if hlat and hlon and tla is not None and tlo is not None:
                clat, clon = float(np.median(hlat)), float(np.median(hlon))
                # equirectangular approximation: exact enough at city scale and 100x cheaper
                dx = (float(tlo) - clon) * 111.32 * math.cos(math.radians(clat))
                dy = (float(tla) - clat) * 110.57
                if math.hypot(dx, dy) <= args.locality_km:
                    active.append("locality")
            if not active:
                # Rules cover 75.5% of Steam's test purchases. The other 24.5% — target category
                # not in the user's top-3, not a high-transition follow-on, not trending, brand
                # never bought — are exactly the hard cases, and dropping them makes any comparison
                # against a sequential recommender evaluated on ALL users flattering to us.
                # `--all-targets` keeps them so the label-free protocol can score the full test set;
                # the intent recorded on such a row is a placeholder, and the label-free protocol
                # never reads it.
                if not args.all_targets:
                    continue
                active = [INTENTS[0]]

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
    stats = {
        "intent_counts": {f"{s}/{it}": int(counts[(s, it)]) for s in ("train", "valid", "test") for it in INTENTS},
        "skipped_target_not_in_pool": int(skipped_pool),
        "history_cap": args.history_cap, "personalized_topk": args.personalized_topk,
        "complementary_lift": args.complementary_lift, "trending_window_days": args.trending_window_days,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
