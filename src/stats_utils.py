"""Shared statistics for trending pool + entity burst (used by build_targets and build_context)."""
from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd


# ---------- Trending pool ----------

def compute_trending_pools(
    click_events: pd.DataFrame,
    query_minutes: Iterable[pd.Timestamp],
    window_hours: float = 1.0,
    quantile: float = 0.95,
) -> dict:
    """Sliding-window trending pool, keyed by minute-floored timestamp.

    Args:
        click_events: DataFrame with columns ['time', 'news_id'], NOT REQUIRED to be sorted.
        query_minutes: iterable of pd.Timestamp (any precision); we floor to minute.
        window_hours: width of look-back window.
        quantile: news with click count >= this quantile of in-window counts → pool.

    Returns:
        dict[pd.Timestamp(minute), dict] with keys:
            'pool': set[str] news_ids in trending pool,
            'threshold': float (the quantile-cutoff click count),
            'window_total': int (total clicks in the window),
            'unique_news': int (unique news with >=1 click in window).

    Algorithm: events sorted by time, two-pointer sliding window, recompute pool at each query minute.
    """
    if len(click_events) == 0:
        return {}
    ev = click_events.sort_values("time", kind="mergesort").reset_index(drop=True)
    times = ev["time"].values
    ids = ev["news_id"].values

    qm = sorted({pd.Timestamp(t).floor("min") for t in query_minutes})
    window = pd.Timedelta(hours=window_hours)

    out: dict = {}
    counter: Counter[str] = Counter()
    i_left = 0  # smallest unexpired index
    i_right = 0  # smallest unprocessed index (== first index strictly > current right edge)
    n = len(ev)

    for m in qm:
        right_edge = np.datetime64(m)
        left_edge = np.datetime64(m - window)
        # advance right (include events with time <= right_edge)
        while i_right < n and times[i_right] <= right_edge:
            counter[ids[i_right]] += 1
            i_right += 1
        # advance left (drop events with time < left_edge — strictly before window)
        while i_left < i_right and times[i_left] < left_edge:
            nid = ids[i_left]
            counter[nid] -= 1
            if counter[nid] <= 0:
                del counter[nid]
            i_left += 1

        if not counter:
            out[m] = {
                "pool": set(),
                "threshold": float("nan"),
                "window_total": 0,
                "unique_news": 0,
                "pool_counts": {},
            }
            continue

        counts = np.fromiter(counter.values(), dtype=np.int64, count=len(counter))
        thr = float(np.quantile(counts, quantile))
        pool_counts = {nid: c for nid, c in counter.items() if c >= thr}
        out[m] = {
            "pool": set(pool_counts.keys()),
            "threshold": thr,
            "window_total": int(counts.sum()),
            "unique_news": int(counts.size),
            "pool_counts": pool_counts,  # news_id -> in-window click count (for ranking titles)
        }
    return out


# ---------- Entity day frequency + burst ----------

def compute_entity_day_freq(news_meta: pd.DataFrame, first_seen: pd.DataFrame) -> dict:
    """For each entity e, dict[date] = #news whose first_seen date == d AND e in entities(news).

    Args:
        news_meta: DataFrame with columns ['news_id', 'entity_ids'] (entity_ids = list[str]).
        first_seen: DataFrame with columns ['news_id', 'first_seen_time'].

    Returns:
        dict[entity_id -> dict[pd.Timestamp(date) -> int]]
    """
    fs = first_seen.copy()
    fs["first_seen_date"] = pd.to_datetime(fs["first_seen_time"]).dt.normalize()
    nm = news_meta[["news_id", "entity_ids"]].merge(fs[["news_id", "first_seen_date"]], on="news_id", how="inner")

    # explode entities × first_seen_date
    rows = []
    for ents, d in zip(nm["entity_ids"].values, nm["first_seen_date"].values):
        if ents is None:
            continue
        # entity_ids round-trips as np.ndarray from parquet; treat both list and ndarray
        if hasattr(ents, "__len__") and len(ents) == 0:
            continue
        for e in ents:
            rows.append((e, d))
    if not rows:
        return {}
    df = pd.DataFrame(rows, columns=["entity_id", "date"])
    counts = df.groupby(["entity_id", "date"], sort=False).size().reset_index(name="n")

    out: dict = {}
    for e, d, n in zip(counts["entity_id"].values, counts["date"].values, counts["n"].values):
        out.setdefault(e, {})[pd.Timestamp(d)] = int(n)
    return out


def is_entity_burst(
    today_freq: int,
    baseline_freqs: list[int],
    burst_ratio: float = 3.0,
    min_today: int = 2,
) -> bool:
    """Returns True iff entity is bursting today.

    Rule (handles baseline=0 robustly):
        burst iff today_freq >= max(burst_ratio * mean(baseline_freqs), min_today)

    - If baseline is empty (no historical days available), returns False (caller should mark N/A).
    - min_today guards against 'every brand-new entity bursts trivially'.
    """
    if not baseline_freqs:
        return False
    baseline_avg = float(np.mean(baseline_freqs))
    return today_freq >= max(burst_ratio * baseline_avg, float(min_today))


def baseline_freqs_for_entity(
    entity_id: str,
    today_date: pd.Timestamp,
    day_freq_lookup: dict,
    baseline_window_days: int,
    data_start_date: pd.Timestamp,
) -> list[int]:
    """Returns list of daily freqs for entity_id over [today-N, today-1] capped by data_start_date.

    Length = min(baseline_window_days, days_since_start). Empty if today == data_start_date.
    """
    days_avail = (today_date - data_start_date).days
    if days_avail <= 0:
        return []
    n_days = min(baseline_window_days, days_avail)
    per_day = day_freq_lookup.get(entity_id, {})
    out = []
    for k in range(1, n_days + 1):
        d = today_date - pd.Timedelta(days=k)
        out.append(int(per_day.get(d, 0)))
    return out
