"""Step 2 — build 4-source targets per impression and run GO/NO-GO threshold check.

Sources:
    Trending     — clicked news in [t-1h, t] global top-5% click pool.
    Personalized — clicked news whose category ∈ user's history top-3 categories.
    Exploratory  — clicked news whose category ∉ user's history top-5 categories.
    Zeitgeist    — clicked news first_seen within 24h of t AND has an entity bursting today
                   (today_freq >= 3x mean of prior 3-day baseline AND today_freq >= 2).

N/A handling (per §B2-a):
    Personalized / Exploratory N/A if history is empty (no profile to compare against).
    Zeitgeist    N/A on day 1 (no baseline available).
    Trending     N/A only if the [t-1h] pool is empty (rare in practice).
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


def parse_history(s: str) -> list[str]:
    if not s:
        return []
    return s.split()


def main() -> None:
    project_root = Path("/Users/jcliang/Desktop/Project")
    cfg = load_config(project_root)
    tcfg = cfg["targets"]

    print("Loading processed data...")
    behaviors = pd.read_parquet(project_root / cfg["paths"]["behaviors_parquet"])
    news_meta = pd.read_parquet(project_root / cfg["paths"]["news_meta_parquet"])
    first_seen = pd.read_parquet(project_root / cfg["paths"]["news_first_seen_parquet"])
    print(f"  behaviors: {len(behaviors):,}")
    print(f"  news_meta: {len(news_meta):,}")
    print(f"  first_seen: {len(first_seen):,}")

    # Lookups (entity_ids round-trips as ndarray from parquet → coerce to tuple of str)
    cat_of = dict(zip(news_meta["news_id"], news_meta["category"]))
    ents_of = {
        nid: tuple(str(x) for x in (e if e is not None else []))
        for nid, e in zip(news_meta["news_id"], news_meta["entity_ids"])
    }
    fs_of = dict(zip(first_seen["news_id"], pd.to_datetime(first_seen["first_seen_time"])))

    # ---------- Build click event stream (positives only) ----------
    print("\nBuilding click event stream (positives only) for trending pool...")
    click_rows: list[tuple[pd.Timestamp, str]] = []
    impressions_parsed: list[list[tuple[str, int]]] = []
    histories_parsed: list[list[str]] = []
    for imp_str, hist_str, t in zip(
        behaviors["impressions"].values,
        behaviors["history"].values,
        behaviors["time"].values,
    ):
        items = parse_impressions(imp_str)
        impressions_parsed.append(items)
        histories_parsed.append(parse_history(hist_str))
        for nid, lab in items:
            if lab == 1:
                click_rows.append((t, nid))
    click_events = pd.DataFrame(click_rows, columns=["time", "news_id"])
    print(f"  click events: {len(click_events):,}")

    # ---------- Trending pools, keyed by minute ----------
    print("Computing trending pools (per unique minute)...")
    query_minutes = behaviors["time"].dt.floor("min").unique()
    print(f"  unique query minutes: {len(query_minutes):,}")
    pools = compute_trending_pools(
        click_events,
        query_minutes,
        window_hours=float(tcfg["trending_window_hours"]),
        quantile=float(tcfg["trending_quantile"]),
    )
    nonempty_pool = sum(1 for v in pools.values() if v["pool"])
    print(f"  minutes with non-empty trending pool: {nonempty_pool:,} / {len(pools):,}")

    # ---------- Entity day-freq for Zeitgeist burst ----------
    print("Computing entity day-frequency lookup...")
    day_freq = compute_entity_day_freq(news_meta, first_seen)
    print(f"  entities with first_seen day-counts: {len(day_freq):,}")

    data_start_date = pd.Timestamp(behaviors["time"].min()).normalize()
    print(f"  data_start_date = {data_start_date.date()}")

    # ---------- Per-impression target assignment ----------
    print("\nAssigning 4-source targets per impression...")
    burst_ratio = float(tcfg["zeitgeist_burst_ratio"])
    baseline_window_days = int(tcfg["zeitgeist_baseline_window_days"])
    min_today = int(tcfg.get("zeitgeist_min_today_count", 2))
    age_hours = float(tcfg["zeitgeist_news_age_hours"])
    top3_k = int(tcfg["personalized_top_k_cat"])
    top5_k = int(tcfg["exploratory_top_k_cat"])

    # Cache today-freq for entity-day pairs we encounter
    # (avoid repeated lookups; day_freq is dict-of-dict already, so just use it directly)

    # Cache baseline-freq results per (entity, today_date)
    baseline_cache: dict[tuple[str, pd.Timestamp], list[int]] = {}

    rows = []
    n = len(behaviors)
    log_every = max(1, n // 20)
    for i, (imp_id, uid, t, items, hist) in enumerate(
        zip(
            behaviors["impression_id"].values,
            behaviors["user_id"].values,
            behaviors["time"].values,
            impressions_parsed,
            histories_parsed,
        )
    ):
        if i % log_every == 0:
            print(f"    {i:,}/{n:,} ({100*i/n:.1f}%)")

        t_ts = pd.Timestamp(t)
        t_min = t_ts.floor("min")
        today_date = t_ts.normalize()
        days_avail_before = (today_date - data_start_date).days  # 0 on day 1

        # History-based features
        if hist:
            hist_cats = [cat_of.get(nid) for nid in hist if cat_of.get(nid) is not None]
            cat_counter = Counter(hist_cats)
            top3 = [c for c, _ in cat_counter.most_common(top3_k)]
            top5 = [c for c, _ in cat_counter.most_common(top5_k)]
        else:
            top3, top5 = [], []

        # Clicked news this impression
        clicked = [nid for nid, lab in items if lab == 1]

        # Pool for this minute
        pool_info = pools.get(t_min)
        pool_set = pool_info["pool"] if pool_info else set()
        trending_applicable = bool(pool_set)

        personalized_applicable = bool(top3)
        exploratory_applicable = bool(top5)
        zeitgeist_applicable = days_avail_before >= 1

        trending_tg, personalized_tg, exploratory_tg, zeitgeist_tg = [], [], [], []

        for c in clicked:
            cat = cat_of.get(c)

            # Trending
            if trending_applicable and c in pool_set:
                trending_tg.append(c)

            # Personalized: category match within history top-3
            if personalized_applicable and cat is not None and cat in top3:
                personalized_tg.append(c)

            # Exploratory: category NOT in history top-5
            if exploratory_applicable and cat is not None and cat not in top5:
                exploratory_tg.append(c)

            # Zeitgeist: recent + bursting entity
            if zeitgeist_applicable:
                fs_t = fs_of.get(c)
                if fs_t is not None:
                    age_h = (t_ts - fs_t).total_seconds() / 3600.0
                    if 0.0 <= age_h < age_hours:
                        ents = ents_of.get(c, ())
                        bursting = False
                        for e in ents:
                            today_n = day_freq.get(e, {}).get(today_date, 0)
                            if today_n < min_today:
                                continue
                            key = (e, today_date)
                            base = baseline_cache.get(key)
                            if base is None:
                                base = baseline_freqs_for_entity(
                                    e,
                                    today_date,
                                    day_freq,
                                    baseline_window_days,
                                    data_start_date,
                                )
                                baseline_cache[key] = base
                            if is_entity_burst(today_n, base, burst_ratio, min_today):
                                bursting = True
                                break
                        if bursting:
                            zeitgeist_tg.append(c)

        rows.append(
            {
                "impression_id": int(imp_id),
                "user_id": str(uid),
                "time": t_ts,
                "n_clicked": len(clicked),
                "trending_target": trending_tg,
                "personalized_target": personalized_tg,
                "exploratory_target": exploratory_tg,
                "zeitgeist_target": zeitgeist_tg,
                "trending_applicable": trending_applicable,
                "personalized_applicable": personalized_applicable,
                "exploratory_applicable": exploratory_applicable,
                "zeitgeist_applicable": zeitgeist_applicable,
                "top3_cat": top3,
                "top5_cat": top5,
            }
        )

    targets_df = pd.DataFrame(rows)
    out_path = project_root / cfg["paths"]["targets_parquet"]
    targets_df.to_parquet(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # ---------- Verification report ----------
    acceptance = tcfg.get("acceptance", {})
    print("\n" + "=" * 70)
    print("STEP 2 — TARGET VERIFICATION")
    print("=" * 70)
    print(f"total impressions: {len(targets_df):,}")
    print(f"avg clicks / impression: {targets_df['n_clicked'].mean():.3f} "
          f"(this is the hard ceiling on the SUM of all per-source avgs)")
    sources = ["trending", "personalized", "exploratory", "zeitgeist"]
    summary = []
    for s in sources:
        col = f"{s}_target"
        appcol = f"{s}_applicable"
        tg_lens = targets_df[col].map(len)
        n_app = int(targets_df[appcol].sum())
        n_total = len(targets_df)
        avg_app = float(tg_lens[targets_df[appcol]].mean()) if n_app else float("nan")
        avg_all = float(tg_lens.mean())
        has_rate = float((tg_lens[targets_df[appcol]] >= 1).mean()) if n_app else float("nan")
        summary.append((s, avg_app, avg_all, has_rate, n_app, n_total))

    print(f"\n{'source':14s} {'avg(applic.)':>14s} {'avg(all)':>10s} {'≥1 rate':>9s} {'#applic.':>11s} {'#total':>10s}")
    print("-" * 70)
    for s, avg_app, avg_all, has_rate, n_app, n_total in summary:
        print(f"{s:14s} {avg_app:>14.3f} {avg_all:>10.3f} {has_rate:>8.2%} {n_app:>11,d} {n_total:>10,d}")

    print("\n=== GO / NO-GO check (re-calibrated per-impression; PRIMARY = hit-rate) ===")
    print("    [original spec gate of avg>=5 is unreachable at 1.5 clicks/impr — see config note]")
    fails = []
    for s, avg_app, avg_all, has_rate, n_app, n_total in summary:
        crit = acceptance.get(s, {})
        min_avg = float(crit.get("min_avg", 0.0))
        min_hit = float(crit.get("min_hit_rate", 0.0))
        ok_avg = avg_app >= min_avg
        ok_hit = has_rate >= min_hit
        ok = ok_avg and ok_hit
        marker = "✓" if ok else "✗"
        print(f"  {marker} {s:14s} avg={avg_app:.3f} (≥{min_avg}) {'ok' if ok_avg else 'LOW':>3s}"
              f"  |  hit={has_rate:.2%} (≥{min_hit:.0%}) {'ok' if ok_hit else 'LOW':>3s}"
              f"  → {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails.append((s, avg_app, has_rate, min_avg, min_hit))
    if fails:
        print("\n!! FAIL summary (do NOT auto-relax; report to user):")
        for s, av, hr, ma, mh in fails:
            print(f"    {s}: avg={av:.3f} (need {ma})  hit={hr:.2%} (need {mh:.0%})")
        print("\n  Relaxation menu (per spec §3):")
        print("    Trending  → window [t-1h]→[t-3h] OR quantile 95%→90%")
        print("    Explor.   → binary→continuous novelty (1 - cat-share-in-history)")
        print("    Zeitgeist → ratio 3×→2×, window 24h→48h, baseline 3d→1d")
    else:
        print("\n  ALL PASS — proceed to Step 3.")

    # Overlap matrix (|A∩B| / |A∪B| Jaccard, over impressions where both applicable)
    print("\n=== Pairwise target overlap (Jaccard over clicked-news sets) ===")
    print("  (denominator = impressions where both sources applicable AND each has ≥1 target)")
    print(f"{'pair':32s} {'Jaccard':>8s} {'#both-active':>14s}")
    for i, a in enumerate(sources):
        for b in sources[i + 1 :]:
            mask = (
                targets_df[f"{a}_applicable"]
                & targets_df[f"{b}_applicable"]
                & (targets_df[f"{a}_target"].map(len) > 0)
                & (targets_df[f"{b}_target"].map(len) > 0)
            )
            sub = targets_df[mask]
            if len(sub) == 0:
                print(f"  {a:>13s} ∩ {b:<13s} {'n/a':>8s} {0:>14,d}")
                continue
            jaccs = []
            for ta, tb in zip(sub[f"{a}_target"], sub[f"{b}_target"]):
                sa, sb = set(ta), set(tb)
                u = sa | sb
                jaccs.append(len(sa & sb) / len(u) if u else 0.0)
            print(f"  {a:>13s} ∩ {b:<13s} {np.mean(jaccs):>8.3f} {len(sub):>14,d}")

    # Day-1 (no Zeitgeist baseline) sanity print
    n_zg_napp = int((~targets_df["zeitgeist_applicable"]).sum())
    print(f"\nZeitgeist N/A (day-1 impressions): {n_zg_napp:,} ({n_zg_napp/len(targets_df):.2%})")
    print(f"Personalized/Exploratory N/A (empty-history): "
          f"{int((~targets_df['personalized_applicable']).sum()):,} "
          f"({(~targets_df['personalized_applicable']).mean():.2%})")
    print(f"Trending N/A (empty pool minute): "
          f"{int((~targets_df['trending_applicable']).sum()):,} "
          f"({(~targets_df['trending_applicable']).mean():.2%})")
    print("=" * 70)


if __name__ == "__main__":
    main()
