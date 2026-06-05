"""Step 3 — build two GLOBAL per-time contexts (shared across all users).

TRENDING CONTEXT  (per hour bucket): category distribution + representative titles of the
                  [hour-1h, hour] trending pool. Reuses stats_utils.compute_trending_pools.
ZEITGEIST CONTEXT (per day bucket) : the entities bursting that day (Label text).
                  Reuses stats_utils entity-burst logic.

Temporal-leakage guard: a bucket at time t only uses click/entity stats from BEFORE t.
These are global (NOT per-user) and precomputed once.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from stats_utils import (
    baseline_freqs_for_entity,
    compute_entity_day_freq,
    compute_trending_pools,
    is_entity_burst,
)


def load_config(project_root: Path) -> dict:
    with open(project_root / "config.yaml") as f:
        return yaml.safe_load(f)


def parse_impressions(s: str) -> list[tuple[str, int]]:
    if not s:
        return []
    out = []
    for tok in s.split():
        dash = tok.rfind("-")
        if dash <= 0:
            continue
        try:
            out.append((tok[:dash], int(tok[dash + 1 :])))
        except ValueError:
            continue
    return out


def build_trending_context(
    behaviors: pd.DataFrame,
    news_meta: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    tcfg = cfg["targets"]
    ccfg = cfg["context"]
    topn = int(ccfg["trending_topn_for_text"])

    title_of = dict(zip(news_meta["news_id"], news_meta["title"]))
    cat_of = dict(zip(news_meta["news_id"], news_meta["category"]))

    # click events
    click_rows = []
    for imp_str, t in zip(behaviors["impressions"].values, behaviors["time"].values):
        for nid, lab in parse_impressions(imp_str):
            if lab == 1:
                click_rows.append((t, nid))
    click_events = pd.DataFrame(click_rows, columns=["time", "news_id"])

    # query at each HOUR bucket present in the data (top of hour)
    hours = pd.DatetimeIndex(behaviors["time"]).floor("h").unique().sort_values()
    pools = compute_trending_pools(
        click_events,
        hours,
        window_hours=float(tcfg["trending_window_hours"]),
        quantile=float(tcfg["trending_quantile"]),
    )

    rows = []
    for h in hours:
        info = pools.get(pd.Timestamp(h).floor("min"))
        if not info or not info["pool"]:
            rows.append({"hour_bucket": pd.Timestamp(h), "n_pool": 0, "context_text": "", "is_empty": True})
            continue
        pool_counts = info["pool_counts"]
        # category distribution
        cat_counter = Counter()
        for nid in info["pool"]:
            c = cat_of.get(nid)
            if c:
                cat_counter[c] += 1
        cat_str = ", ".join(f"{c} ({n})" for c, n in cat_counter.most_common(6))
        # representative titles: top by in-window click count
        top_news = sorted(pool_counts.items(), key=lambda kv: kv[1], reverse=True)[:topn]
        titles = []
        for nid, cnt in top_news:
            ttl = title_of.get(nid, "")
            if ttl:
                titles.append(f'"{ttl}" [{cat_of.get(nid,"?")}, {cnt} clicks]')
        text = (
            f"Top trending categories: {cat_str}. "
            f"Trending stories: " + "; ".join(titles)
        )
        rows.append(
            {
                "hour_bucket": pd.Timestamp(h),
                "n_pool": len(info["pool"]),
                "context_text": text,
                "is_empty": False,
            }
        )
    return pd.DataFrame(rows).sort_values("hour_bucket").reset_index(drop=True)


def build_zeitgeist_context(
    behaviors: pd.DataFrame,
    news_meta: pd.DataFrame,
    first_seen: pd.DataFrame,
    entity_vocab: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    tcfg = cfg["targets"]
    ccfg = cfg["context"]
    topn = int(ccfg["zeitgeist_topn_entities"])
    burst_ratio = float(tcfg["zeitgeist_burst_ratio"])
    baseline_window_days = int(tcfg["zeitgeist_baseline_window_days"])
    min_today = int(tcfg.get("zeitgeist_min_today_count", 2))

    label_of = dict(zip(entity_vocab["entity_id"], entity_vocab["label"]))
    day_freq = compute_entity_day_freq(news_meta, first_seen)

    data_start_date = pd.Timestamp(behaviors["time"].min()).normalize()
    days = pd.DatetimeIndex(behaviors["time"]).normalize().unique().sort_values()

    rows = []
    for d in days:
        d = pd.Timestamp(d)
        days_avail_before = (d - data_start_date).days
        if days_avail_before < 1:
            rows.append({"day_bucket": d, "n_burst": 0, "context_text": "", "is_empty": True})
            continue
        # find entities bursting on day d
        bursts = []  # (entity_id, today_freq, ratio)
        for e, per_day in day_freq.items():
            today_n = per_day.get(d, 0)
            if today_n < min_today:
                continue
            base = baseline_freqs_for_entity(e, d, day_freq, baseline_window_days, data_start_date)
            if not base:
                continue
            if is_entity_burst(today_n, base, burst_ratio, min_today):
                base_avg = float(np.mean(base)) if base else 0.0
                ratio = today_n / base_avg if base_avg > 0 else float("inf")
                bursts.append((e, today_n, ratio))
        if not bursts:
            rows.append({"day_bucket": d, "n_burst": 0, "context_text": "", "is_empty": True})
            continue
        # rank by today_freq then ratio
        bursts.sort(key=lambda x: (x[1], x[2]), reverse=True)
        top = bursts[:topn]
        parts = []
        for e, n, r in top:
            lbl = label_of.get(e, e)
            ratio_str = "∞" if r == float("inf") else f"{r:.1f}x"
            parts.append(f"{lbl} ({n} stories, {ratio_str})")
        text = f"Burst events/entities today: " + "; ".join(parts)
        rows.append({"day_bucket": d, "n_burst": len(bursts), "context_text": text, "is_empty": False})
    return pd.DataFrame(rows).sort_values("day_bucket").reset_index(drop=True)


def main() -> None:
    project_root = Path("/Users/jcliang/Desktop/Project")
    cfg = load_config(project_root)

    print("Loading processed data...")
    behaviors = pd.read_parquet(project_root / cfg["paths"]["behaviors_parquet"])
    news_meta = pd.read_parquet(project_root / cfg["paths"]["news_meta_parquet"])
    first_seen = pd.read_parquet(project_root / cfg["paths"]["news_first_seen_parquet"])
    entity_vocab = pd.read_parquet(project_root / cfg["paths"]["entity_vocab_parquet"])

    print("Building TRENDING context (per hour)...")
    trending_ctx = build_trending_context(behaviors, news_meta, cfg)
    trending_ctx.to_parquet(project_root / cfg["paths"]["trending_context_parquet"], index=False)

    print("Building ZEITGEIST context (per day)...")
    zeitgeist_ctx = build_zeitgeist_context(behaviors, news_meta, first_seen, entity_vocab, cfg)
    zeitgeist_ctx.to_parquet(project_root / cfg["paths"]["zeitgeist_context_parquet"], index=False)

    # ---------- Verification report ----------
    print("\n" + "=" * 70)
    print("STEP 3 — CONTEXT VERIFICATION")
    print("=" * 70)

    n_hours = len(trending_ctx)
    n_empty_hours = int(trending_ctx["is_empty"].sum())
    print(f"\nTRENDING context: {n_hours} hour buckets, "
          f"{n_empty_hours} empty ({n_empty_hours/max(1,n_hours):.1%})")
    print(f"  hour range: {trending_ctx['hour_bucket'].min()} → {trending_ctx['hour_bucket'].max()}")
    print(f"  avg pool size (non-empty): {trending_ctx.loc[~trending_ctx['is_empty'],'n_pool'].mean():.1f}")

    n_days = len(zeitgeist_ctx)
    n_empty_days = int(zeitgeist_ctx["is_empty"].sum())
    print(f"\nZEITGEIST context: {n_days} day buckets, "
          f"{n_empty_days} empty ({n_empty_days/max(1,n_days):.1%})")
    print(f"  day range: {zeitgeist_ctx['day_bucket'].min().date()} → {zeitgeist_ctx['day_bucket'].max().date()}")
    nonempty_z = zeitgeist_ctx.loc[~zeitgeist_ctx["is_empty"]]
    if len(nonempty_z):
        print(f"  avg #burst entities/day (non-empty): {nonempty_z['n_burst'].mean():.1f}")

    # Samples
    print("\n" + "-" * 70)
    print("SAMPLE TRENDING CONTEXTS (3 hour buckets):")
    print("-" * 70)
    sample_rows = trending_ctx[~trending_ctx["is_empty"]].iloc[[0, len(trending_ctx)//2, -1]] \
        if (~trending_ctx["is_empty"]).sum() >= 3 else trending_ctx[~trending_ctx["is_empty"]]
    for _, r in sample_rows.iterrows():
        print(f"\n[{r['hour_bucket']}]  (pool={r['n_pool']})")
        txt = r["context_text"]
        print("  " + (txt[:400] + " ..." if len(txt) > 400 else txt))

    print("\n" + "-" * 70)
    print("ALL ZEITGEIST CONTEXTS (one per day):")
    print("-" * 70)
    for _, r in zeitgeist_ctx.iterrows():
        tag = "EMPTY" if r["is_empty"] else f"{r['n_burst']} bursts"
        print(f"\n[{r['day_bucket'].date()}]  ({tag})")
        if not r["is_empty"]:
            txt = r["context_text"]
            print("  " + (txt[:500] + " ..." if len(txt) > 500 else txt))

    print("\n" + "=" * 70)
    print("OUTPUTS:")
    print(f"  {cfg['paths']['trending_context_parquet']}")
    print(f"  {cfg['paths']['zeitgeist_context_parquet']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
