"""Step 1 — load Amazon Beauty (5-core benchmark) + metadata, build sequences, print profile.

Pure exploration: load & stat only, construct NO sources. Run:
    python src/load_amazon.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(PROJECT_ROOT / "config_amazon.yaml") as f:
        return yaml.safe_load(f)


def load_interactions(cfg: dict) -> pd.DataFrame:
    """Concatenate the 3 leave-one-out splits into one time-sorted interaction table.

    The benchmark split is already 5-core + leave-one-out (train=history, valid=2nd-last,
    test=last target). We merge them to recover each user's FULL purchase sequence, tagging
    which split each row came from so Step 2 can pick the leave-one-out target later.
    """
    frames = []
    for split, key in [("train", "train_csv"), ("valid", "valid_csv"), ("test", "test_csv")]:
        df = pd.read_csv(
            PROJECT_ROOT / cfg["paths"][key],
            dtype={"user_id": "string", "parent_asin": "string", "rating": "float32", "timestamp": "int64"},
        )
        df["split"] = split
        frames.append(df)
    inter = pd.concat(frames, ignore_index=True)
    inter = inter.rename(columns={"parent_asin": "item_id"})
    # timestamp is 13-digit ms unix → datetime
    inter["dt"] = pd.to_datetime(inter["timestamp"], unit="ms")
    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    return inter


def load_metadata(cfg: dict, needed_items: set[str]) -> pd.DataFrame:
    """Stream the 2.8GB jsonl, keep only items that appear in interactions."""
    path = PROJECT_ROOT / cfg["paths"]["meta_jsonl"]
    rows = []
    n = 0
    with open(path) as f:
        for line in f:
            n += 1
            d = json.loads(line)
            pid = d.get("parent_asin")
            if pid is None or pid not in needed_items:
                continue
            cats = d.get("categories") or []
            # price is mixed: floats, None, and junk strings like '—' → coerce to float or None
            raw_price = d.get("price")
            try:
                price = float(raw_price)
            except (TypeError, ValueError):
                price = None
            rows.append(
                {
                    "item_id": pid,
                    "title": d.get("title") or "",
                    "categories": cats,                       # full hierarchical list
                    "cat_fine": cats[-1] if cats else None,   # finest level
                    "cat_top": cats[0] if cats else None,     # coarsest level
                    "cat_depth": len(cats),
                    "brand": d.get("store") or "",
                    "price": price,
                    "rating_number": d.get("rating_number"),
                    "average_rating": d.get("average_rating"),
                }
            )
    print(f"  scanned {n:,} meta records, matched {len(rows):,} to interaction items")
    return pd.DataFrame(rows)


def print_profile(inter: pd.DataFrame, meta: pd.DataFrame) -> None:
    print("\n" + "=" * 64)
    print("STEP 1 — AMAZON BEAUTY DATA PROFILE")
    print("=" * 64)

    # 1. scale
    n_users = inter["user_id"].nunique()
    n_items = inter["item_id"].nunique()
    print(f"\n[1] SCALE")
    print(f"  interactions : {len(inter):,}")
    print(f"  unique users : {n_users:,}")
    print(f"  unique items : {n_items:,}")
    print(f"  items w/ meta: {meta['item_id'].nunique():,} "
          f"({meta['item_id'].nunique()/n_items:.1%} of interaction items)")

    # 2. timestamp
    print(f"\n[2] TIMESTAMP")
    print(f"  sample raw values : {inter['timestamp'].head(3).tolist()} (13-digit ms unix)")
    tmin, tmax = inter["dt"].min(), inter["dt"].max()
    span = tmax - tmin
    print(f"  earliest : {tmin}")
    print(f"  latest   : {tmax}")
    print(f"  span     : {span.days} days (~{span.days/365.25:.1f} years)")

    # 3. sequence length
    seqlen = inter.groupby("user_id").size()
    print(f"\n[3] SEQUENCE LENGTH (interactions/user)")
    print(f"  mean {seqlen.mean():.2f} | median {seqlen.median():.0f} | "
          f"min {seqlen.min()} | max {seqlen.max()}")
    for p in [50, 75, 90, 95, 99]:
        print(f"    p{p}: {np.percentile(seqlen, p):.0f}")
    print(f"  users with >=3 interactions (leave-one-out needs >=3): "
          f"{(seqlen >= 3).sum():,} ({(seqlen >= 3).mean():.1%})")

    # 4. category hierarchy
    print(f"\n[4] CATEGORY HIERARCHY")
    depth_dist = meta["cat_depth"].value_counts().sort_index()
    print(f"  depth distribution: {dict(depth_dist)}")
    print(f"  unique FINEST categories (cat_fine): {meta['cat_fine'].nunique():,}")
    print(f"  unique COARSEST categories (cat_top): {meta['cat_top'].nunique():,}")
    print(f"  10 sample category paths:")
    for c in meta["categories"].head(10):
        print(f"    {c}")
    print(f"  top-10 finest categories by item count:")
    for cat, cnt in meta["cat_fine"].value_counts().head(10).items():
        print(f"    {cnt:6,}  {cat}")

    # 5. per-user category coverage (Exploratory signal precondition)
    item2fine = dict(zip(meta["item_id"], meta["cat_fine"]))
    inter["_fine"] = inter["item_id"].map(item2fine)
    user_ncat = inter.dropna(subset=["_fine"]).groupby("user_id")["_fine"].nunique()
    print(f"\n[5] PER-USER FINEST-CATEGORY COVERAGE (Exploratory precondition)")
    print(f"  mean {user_ncat.mean():.2f} | median {user_ncat.median():.0f} distinct categories/user")
    print(f"  users touching >=2 categories: {(user_ncat >= 2).mean():.1%} "
          f"(if low → little 'cross-category' to explore)")
    print(f"  users touching only 1 category: {(user_ncat == 1).mean():.1%}")

    # 6. temporal sparsity
    print(f"\n[6] TEMPORAL DISTRIBUTION (interactions per year)")
    by_year = inter["dt"].dt.year.value_counts().sort_index()
    for yr, cnt in by_year.items():
        bar = "#" * int(40 * cnt / by_year.max())
        print(f"    {yr}: {cnt:>9,}  {bar}")
    print("=" * 64)


def main() -> None:
    cfg = load_config()
    proc = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    proc.mkdir(parents=True, exist_ok=True)

    print("Loading interactions (3 leave-one-out splits)...")
    inter = load_interactions(cfg)
    print(f"  total interactions: {len(inter):,}")

    print("Loading metadata (streaming 2.8GB jsonl, keeping only interaction items)...")
    needed = set(inter["item_id"].unique())
    meta = load_metadata(cfg, needed)

    print("Writing parquet outputs...")
    out_inter = inter[["user_id", "item_id", "rating", "timestamp", "dt", "split"]].copy()
    out_inter.to_parquet(PROJECT_ROOT / cfg["paths"]["interactions_parquet"], index=False)
    meta.to_parquet(PROJECT_ROOT / cfg["paths"]["item_meta_parquet"], index=False)

    print_profile(inter, meta)
    print("\nOUTPUTS:")
    print(f"  {cfg['paths']['interactions_parquet']}")
    print(f"  {cfg['paths']['item_meta_parquet']}")


if __name__ == "__main__":
    main()
