"""SFT Step 1 — confirm the four-source targets from Week 1-2 are in hand.

Read-only. Consumes the Week 1-2 artifacts (targets / news_meta / first_seen /
trending_context / zeitgeist_context) and reports the acceptance numbers required
by sft_data_task_spec.md Step 1:

  - four-source target counts (target instances, applicable impressions, hit impressions),
  - completeness of (user, item, category, timestamp) per target,
  - category-field non-empty rate among target news,
  - CONTEXT (trending hour buckets / zeitgeist day buckets) coverage over impressions.

Nothing is written; this step only verifies and prints.

Run:  python src/check_sft_step1.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Portable project root: src/ sits directly under the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["personalized", "exploratory", "trending", "zeitgeist"]


def load_config() -> dict:
    with open(PROJECT_ROOT / "config_sft.yaml") as f:
        return yaml.safe_load(f)


def p(rel: str) -> Path:
    return PROJECT_ROOT / rel


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]

    print("=" * 72)
    print("SFT STEP 1 — CONFIRM FOUR-SOURCE TARGETS IN HAND")
    print(f"project_root = {PROJECT_ROOT}")
    print("=" * 72)

    # ---- Load Week 1-2 artifacts ----
    targets = pd.read_parquet(p(paths["targets_parquet"]))
    news_meta = pd.read_parquet(p(paths["news_meta_parquet"]))
    first_seen = pd.read_parquet(p(paths["news_first_seen_parquet"]))
    trending_ctx = pd.read_parquet(p(paths["trending_context_parquet"]))
    zeitgeist_ctx = pd.read_parquet(p(paths["zeitgeist_context_parquet"]))

    n_imp = len(targets)
    print(f"\nimpressions in targets.parquet : {n_imp:,}")
    print(f"unique users                   : {targets['user_id'].nunique():,}")
    print(f"news_meta rows                 : {len(news_meta):,}")
    print(f"first_seen rows                : {len(first_seen):,}")
    print(f"time span                      : {targets['time'].min()}  ->  {targets['time'].max()}")
    print(f"avg clicks / impression        : {targets['n_clicked'].mean():.3f}")

    # category lookup (note: news_meta.category is the field that must be non-empty per target)
    cat_of = dict(zip(news_meta["news_id"], news_meta["category"]))
    known_news = set(news_meta["news_id"])

    # ---- (1) four-source target counts ----
    print("\n" + "-" * 72)
    print("(1) FOUR-SOURCE TARGET COUNTS")
    print("-" * 72)
    print(f"{'source':14s} {'#instances':>12s} {'#applic.impr':>13s} {'#hit impr':>11s} "
          f"{'hit-rate(app)':>13s} {'avg/app':>8s}")
    print("-" * 72)
    counts = {}
    for s in SOURCES:
        col = f"{s}_target"
        appcol = f"{s}_applicable"
        lens = targets[col].map(len)
        n_instances = int(lens.sum())                       # total target news across impressions
        n_app = int(targets[appcol].sum())                  # impressions where source is applicable
        n_hit = int(((lens >= 1) & targets[appcol]).sum())  # applicable impressions with >=1 target
        hit_rate = (n_hit / n_app) if n_app else float("nan")
        avg_app = (lens[targets[appcol]].mean()) if n_app else float("nan")
        counts[s] = dict(instances=n_instances, app=n_app, hit=n_hit)
        print(f"{s:14s} {n_instances:>12,d} {n_app:>13,d} {n_hit:>11,d} "
              f"{hit_rate:>12.1%} {avg_app:>8.3f}")
    total_instances = sum(c["instances"] for c in counts.values())
    print("-" * 72)
    print(f"{'TOTAL':14s} {total_instances:>12,d}  (target instances summed across the four sources)")
    print("\nNote: '#instances' = sum of per-impression target list lengths "
          "(matches the proposal's per-source counts).")

    # ---- (2) completeness of (user, item, category, timestamp) ----
    print("\n" + "-" * 72)
    print("(2) PER-TARGET COMPLETENESS  (user / item / category / timestamp)")
    print("-" * 72)
    # Build the flat target table: one row per (impression, source, target_news).
    flat_rows = []
    for uid, t, *cols in zip(
        targets["user_id"], targets["time"],
        targets["personalized_target"], targets["exploratory_target"],
        targets["trending_target"], targets["zeitgeist_target"],
    ):
        for s, lst in zip(SOURCES, cols):
            for nid in lst:
                flat_rows.append((uid, t, s, nid))
    flat = pd.DataFrame(flat_rows, columns=["user_id", "time", "source", "news_id"])
    n_flat = len(flat)

    user_ok = flat["user_id"].notna() & (flat["user_id"].astype(str).str.len() > 0)
    time_ok = flat["time"].notna()
    item_known = flat["news_id"].isin(known_news)
    cat_series = flat["news_id"].map(cat_of)
    cat_ok = cat_series.notna() & (cat_series.astype(str).str.len() > 0)

    print(f"flattened target rows (impression x source x news) : {n_flat:,}")
    print(f"  user_id present        : {user_ok.sum():,} / {n_flat:,}  ({user_ok.mean():.4%})")
    print(f"  timestamp present      : {time_ok.sum():,} / {n_flat:,}  ({time_ok.mean():.4%})")
    print(f"  target news in news_meta: {item_known.sum():,} / {n_flat:,}  ({item_known.mean():.4%})")
    print(f"  category non-empty     : {cat_ok.sum():,} / {n_flat:,}  ({cat_ok.mean():.4%})")
    all_ok = user_ok & time_ok & item_known & cat_ok
    print(f"  ALL FOUR present       : {all_ok.sum():,} / {n_flat:,}  ({all_ok.mean():.4%})")
    if (~item_known).any():
        miss = flat.loc[~item_known, "news_id"].unique()[:10]
        print(f"  !! {int((~item_known).sum()):,} target rows have a news_id absent from news_meta; "
              f"examples: {list(miss)}")

    # Category non-empty rate across the WHOLE news_meta corpus (for context).
    nm_cat_ok = news_meta["category"].notna() & (news_meta["category"].astype(str).str.len() > 0)
    print(f"\nnews_meta category non-empty (corpus-wide): "
          f"{nm_cat_ok.sum():,} / {len(news_meta):,}  ({nm_cat_ok.mean():.4%})")

    # ---- (3) CONTEXT coverage ----
    print("\n" + "-" * 72)
    print("(3) CONTEXT COVERAGE  (per-time trending / zeitgeist)")
    print("-" * 72)
    n_tr = len(trending_ctx)
    n_tr_ne = int((~trending_ctx["is_empty"]).sum())
    print(f"TRENDING context hour buckets : {n_tr} total, {n_tr_ne} non-empty "
          f"({n_tr_ne / max(1, n_tr):.1%})")
    print(f"  range: {trending_ctx['hour_bucket'].min()} -> {trending_ctx['hour_bucket'].max()}")
    n_zg = len(zeitgeist_ctx)
    n_zg_ne = int((~zeitgeist_ctx["is_empty"]).sum())
    print(f"ZEITGEIST context day buckets : {n_zg} total, {n_zg_ne} non-empty "
          f"({n_zg_ne / max(1, n_zg):.1%})")
    print(f"  range: {zeitgeist_ctx['day_bucket'].min().date()} -> {zeitgeist_ctx['day_bucket'].max().date()}")

    # What fraction of impressions can map to a NON-EMPTY context bucket?
    ne_hours = set(pd.to_datetime(trending_ctx.loc[~trending_ctx["is_empty"], "hour_bucket"]))
    ne_days = set(pd.to_datetime(zeitgeist_ctx.loc[~zeitgeist_ctx["is_empty"], "day_bucket"]))
    imp_hour = targets["time"].dt.floor("h")
    imp_day = targets["time"].dt.normalize()
    tr_cov = imp_hour.isin(ne_hours).mean()
    zg_cov = imp_day.isin(ne_days).mean()
    print(f"\nimpressions mapping to a NON-EMPTY trending hour bucket : {tr_cov:.2%}")
    print(f"impressions mapping to a NON-EMPTY zeitgeist day bucket : {zg_cov:.2%}")

    print("\n" + "=" * 72)
    print("STEP 1 COMPLETE — four-source targets confirmed in hand. Review numbers above.")
    print("=" * 72)


if __name__ == "__main__":
    main()
