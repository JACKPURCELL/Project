"""Step 2 — construct Personalized / Exploratory sources on Amazon Beauty (leave-one-out).

target = each user's LAST purchase (the 'test' split row). history = everything before it.
    Personalized : target's finest-category ∈ user's top-K history categories
    Exploratory  : target's finest-category ∉ user's history categories (novel category)
    (+ continuous novelty score reported as fallback)

Run: python src/build_sources_pe.py
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path("/Users/jcliang/Desktop/Project")


def load_config() -> dict:
    with open(PROJECT_ROOT / "config_amazon.yaml") as f:
        return yaml.safe_load(f)


def main() -> None:
    cfg = load_config()
    scfg = cfg["sources"]
    top_k = int(scfg["personalized_top_k_cat"])
    nov_thr = float(scfg["exploratory_novelty_threshold"])

    print("Loading interactions + meta...")
    inter = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["interactions_parquet"])
    meta = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["item_meta_parquet"])
    item2fine = dict(zip(meta["item_id"], meta["cat_fine"]))
    inter["fine"] = inter["item_id"].map(item2fine)
    print(f"  interactions: {len(inter):,} | items with cat: {inter['fine'].notna().mean():.1%}")

    # Derive leave-one-out OURSELVES from the time-sorted sequence (do NOT trust split labels:
    # the downloaded benchmark is a global-timestamp split, NOT per-user last-out).
    # target = each user's chronologically LAST interaction; history = everything before it.
    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    is_last = inter.groupby("user_id")["timestamp"].transform("max") == inter["timestamp"]
    # in case of tie on max timestamp, keep the last row index per user
    last_idx = inter.groupby("user_id").tail(1).index
    targets = inter.loc[last_idx].copy()
    hist = inter.drop(index=last_idx).copy()
    print(f"  users (=targets, leave-one-out last purchase): {targets['user_id'].nunique():,}")
    print(f"  history rows: {len(hist):,}")

    # build per-user history category counter
    hist_valid = hist.dropna(subset=["fine"])
    user_hist_cats = hist_valid.groupby("user_id")["fine"].apply(list).to_dict()

    rows = []
    n = len(targets)
    log_every = max(1, n // 10)
    for i, (uid, tgt_item, tgt_fine) in enumerate(
        zip(targets["user_id"].values, targets["item_id"].values, targets["fine"].values)
    ):
        if i % log_every == 0:
            print(f"    {i:,}/{n:,}")
        hcats = user_hist_cats.get(uid, [])
        if tgt_fine is None or not hcats:
            # no category on target or no usable history → cannot judge; skip from source stats
            rows.append({"user_id": uid, "target_item": tgt_item, "target_fine": tgt_fine,
                         "is_personalized": False, "is_exploratory": False,
                         "novelty_score": np.nan, "judgeable": False})
            continue
        cnt = Counter(hcats)
        top_cats = {c for c, _ in cnt.most_common(top_k)}
        hist_cat_set = set(cnt.keys())
        total = sum(cnt.values())
        share = cnt.get(tgt_fine, 0) / total       # share of target-category in history
        novelty = 1.0 - share
        is_p = tgt_fine in top_cats
        is_e = tgt_fine not in hist_cat_set        # binary: never-purchased category
        rows.append({"user_id": uid, "target_item": tgt_item, "target_fine": tgt_fine,
                     "is_personalized": is_p, "is_exploratory": is_e,
                     "novelty_score": novelty, "judgeable": True})

    tg = pd.DataFrame(rows)
    tg.to_parquet(PROJECT_ROOT / cfg["paths"]["targets_pe_parquet"], index=False)

    # ---------- report ----------
    judge = tg[tg["judgeable"]]
    n_j = len(judge)
    n_users = tg["user_id"].nunique()
    print("\n" + "=" * 64)
    print("STEP 2 — PERSONALIZED / EXPLORATORY")
    print("=" * 64)
    print(f"total targets (users)      : {len(tg):,}")
    print(f"judgeable (target has cat + user has history): {n_j:,} ({n_j/len(tg):.1%})")

    n_p = int(judge["is_personalized"].sum())
    n_e = int(judge["is_exploratory"].sum())
    print(f"\n{'source':14s}{'#targets':>12s}{'% of judgeable':>16s}{'% of all users':>16s}")
    print("-" * 58)
    print(f"{'Personalized':14s}{n_p:>12,}{n_p/n_j:>15.1%}{n_p/n_users:>16.1%}")
    print(f"{'Exploratory':14s}{n_e:>12,}{n_e/n_j:>15.1%}{n_e/n_users:>16.1%}")

    # overlap (should be ~0: top-K ⊂ history, exploratory = not in history → mutually exclusive by def)
    both = int((judge["is_personalized"] & judge["is_exploratory"]).sum())
    neither = int((~judge["is_personalized"] & ~judge["is_exploratory"]).sum())
    print(f"\noverlap P∩E : {both:,} (expected ~0, definitions disjoint)")
    print(f"neither P nor E: {neither:,} ({neither/n_j:.1%})  "
          f"= in-history but outside top-{top_k} (moderate familiarity)")

    # continuous-novelty fallback
    n_nov = int((judge["novelty_score"] >= nov_thr).sum())
    print(f"\ncontinuous-novelty fallback (novelty >= {nov_thr}):")
    print(f"  targets : {n_nov:,} ({n_nov/n_j:.1%} of judgeable)")
    print(f"  novelty distribution: mean {judge['novelty_score'].mean():.3f} | "
          f"median {judge['novelty_score'].median():.3f}")
    for p in [10, 25, 50, 75, 90]:
        print(f"    p{p}: {np.percentile(judge['novelty_score'], p):.3f}")
    print("=" * 64)
    print(f"\nSaved: {cfg['paths']['targets_pe_parquet']}")


if __name__ == "__main__":
    main()
