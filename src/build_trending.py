"""Step 3 — construct Trending under 3 definitions on Amazon Beauty. (THE risk step.)

For each leave-one-out target (user's last purchase of item c at time t):
    T-A : c's purchase count in [t-7d, t)  >= 95th pct of that window's per-item count distribution
    T-B : same with [t-30d, t)
    T-C : c's cumulative rating_number in top-5% (STATIC popularity proxy — leaky/non-temporal,
          included only as a contrast per task spec)

No-future-leakage: windows use only purchases strictly before the target day.
Efficiency: day-granularity. All targets on day d use window [d-Wd, d); per-item window counts
come from one value_counts of the global sorted purchase stream slice, reused for the day's
threshold AND each target's lookup.

Run: python src/build_trending.py
"""
from __future__ import annotations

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
    tcfg = cfg["trending"]
    Wa = int(tcfg["window_a_days"])
    Wb = int(tcfg["window_b_days"])
    q = float(tcfg["quantile"])
    topx = float(tcfg["popularity_topx_pct"])

    print("Loading interactions + meta + P/E targets...")
    inter = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["interactions_parquet"])
    meta = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["item_meta_parquet"])
    pe = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["targets_pe_parquet"])

    inter = inter.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    # global sorted purchase event stream
    ev_ts = inter["dt"].values.astype("datetime64[ns]")
    ev_item = inter["item_id"].values

    # targets = leave-one-out last purchase per user (re-derive, same as Step 2)
    inter_u = inter.sort_values(["user_id", "timestamp"], kind="mergesort")
    last_idx = inter_u.groupby("user_id").tail(1).index
    targets = inter_u.loc[last_idx, ["user_id", "item_id", "dt"]].copy()
    targets["day"] = targets["dt"].dt.normalize()
    print(f"  targets: {len(targets):,} | distinct target days: {targets['day'].nunique():,}")

    Wa_td = np.timedelta64(Wa, "D")
    Wb_td = np.timedelta64(Wb, "D")

    # process per distinct day: one window value_counts serves threshold + all targets that day
    is_A = np.zeros(len(targets), dtype=bool)
    is_B = np.zeros(len(targets), dtype=bool)
    cntA = np.zeros(len(targets), dtype=np.int32)
    cntB = np.zeros(len(targets), dtype=np.int32)

    tgt_items = targets["item_id"].values
    tgt_days = targets["day"].values.astype("datetime64[ns]")
    order = np.argsort(tgt_days, kind="mergesort")
    uniq_days = np.unique(tgt_days)
    print(f"  computing windowed trending over {len(uniq_days):,} distinct days...")

    # map day -> row indices in targets
    from collections import defaultdict
    day_to_rows = defaultdict(list)
    for i, d in enumerate(tgt_days):
        day_to_rows[d].append(i)

    log_every = max(1, len(uniq_days) // 10)
    for di, d in enumerate(uniq_days):
        if di % log_every == 0:
            print(f"    day {di:,}/{len(uniq_days):,}")
        d_ns = d
        # window A: [d-Wa, d)
        loA = np.searchsorted(ev_ts, d_ns - Wa_td, side="left")
        hi = np.searchsorted(ev_ts, d_ns, side="left")
        loB = np.searchsorted(ev_ts, d_ns - Wb_td, side="left")
        rows = day_to_rows[d]

        # value_counts via pandas on the slice
        if hi > loA:
            vcA = pd.Series(ev_item[loA:hi]).value_counts()
            thrA = np.quantile(vcA.values, q) if len(vcA) else np.inf
            vcA_d = vcA.to_dict()
        else:
            thrA, vcA_d = np.inf, {}
        if hi > loB:
            vcB = pd.Series(ev_item[loB:hi]).value_counts()
            thrB = np.quantile(vcB.values, q) if len(vcB) else np.inf
            vcB_d = vcB.to_dict()
        else:
            thrB, vcB_d = np.inf, {}

        for r in rows:
            it = tgt_items[r]
            cA = vcA_d.get(it, 0); cntA[r] = cA
            cB = vcB_d.get(it, 0); cntB[r] = cB
            if cA > 0 and cA >= thrA:
                is_A[r] = True
            if cB > 0 and cB >= thrB:
                is_B[r] = True

    # T-C: static popularity top-X% by rating_number
    rn = meta.dropna(subset=["rating_number"]).copy()
    thr_c = np.quantile(rn["rating_number"].values, 1 - topx)
    pop_items = set(rn[rn["rating_number"] >= thr_c]["item_id"])
    is_C = np.array([it in pop_items for it in tgt_items], dtype=bool)
    print(f"  T-C popularity threshold (rating_number top {topx:.0%}): >= {thr_c:.0f}  "
          f"({len(pop_items):,} items)")

    targets["is_trending_A"] = is_A
    targets["is_trending_B"] = is_B
    targets["is_trending_C"] = is_C
    targets["cnt_A"] = cntA
    targets["cnt_B"] = cntB
    out = targets[["user_id", "item_id", "is_trending_A", "is_trending_B", "is_trending_C", "cnt_A", "cnt_B"]]
    out.to_parquet(PROJECT_ROOT / cfg["paths"]["targets_trending_parquet"], index=False)

    # ---------- report ----------
    n = len(targets)
    # join personalized flag for overlap
    pe_p = dict(zip(pe["user_id"], pe["is_personalized"]))
    is_p = np.array([bool(pe_p.get(u, False)) for u in targets["user_id"].values])

    print("\n" + "=" * 70)
    print("STEP 3 — TRENDING (3 variants)  ★Trending feasibility on e-commerce★")
    print("=" * 70)
    print(f"total targets: {n:,}\n")
    print(f"{'variant':28s}{'#trending':>12s}{'coverage':>11s}{'∩Personalized':>15s}{'overlap%':>10s}")
    print("-" * 76)
    for name, flag in [("T-A (7-day window)", is_A), ("T-B (30-day window)", is_B),
                       ("T-C (static popularity)", is_C)]:
        ntr = int(flag.sum())
        inter_p = int((flag & is_p).sum())
        ov = inter_p / ntr if ntr else float("nan")
        print(f"{name:28s}{ntr:>12,}{ntr/n:>10.1%}{inter_p:>15,}{ov:>9.1%}")

    # window density check
    print(f"\n[window density] purchases per window (among target days):")
    print(f"  T-A 7-day : mean in-window item-count via cnt_A>0 share = "
          f"{(cntA>0).mean():.1%} targets had ANY same-item purchase in prior 7d")
    print(f"  T-B 30-day: {(cntB>0).mean():.1%} targets had ANY same-item purchase in prior 30d")
    print(f"  cnt_A>0 distribution (nonzero): mean {cntA[cntA>0].mean() if (cntA>0).any() else 0:.1f}, "
          f"max {cntA.max()}")
    print(f"  cnt_B>0 distribution (nonzero): mean {cntB[cntB>0].mean() if (cntB>0).any() else 0:.1f}, "
          f"max {cntB.max()}")

    # face validity: print a few T-B trending items
    print(f"\n[face validity] 8 sample T-B trending targets (item title + window count + day):")
    item2title = dict(zip(meta["item_id"], meta["title"]))
    tb_idx = np.where(is_B)[0]
    rng = np.random.default_rng(42)
    for r in rng.choice(tb_idx, size=min(8, len(tb_idx)), replace=False):
        ttl = str(item2title.get(tgt_items[r], ""))[:70]
        day = pd.Timestamp(tgt_days[r]).date()
        print(f"    [{day}] cnt30d={cntB[r]:3d}  {ttl}")
    print("=" * 70)
    print(f"\nSaved: {cfg['paths']['targets_trending_parquet']}")


if __name__ == "__main__":
    main()
