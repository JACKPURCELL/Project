"""Build causally available hourly Zeitgeist contexts and target labels."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from sft_common import load_config, load_entity_labels, parse_impressions, ppath


def _entities(value) -> tuple[str, ...]:
    if value is None:
        return ()
    return tuple(str(item) for item in value)


def build_hourly_bursts(
    entity_events: pd.DataFrame,
    hours: pd.DatetimeIndex,
    *,
    current_hours: float,
    baseline_hours: float,
    min_baseline_hours: float,
    burst_ratio: float,
    min_current: int,
) -> dict[pd.Timestamp, dict[str, tuple[int, float]]]:
    first_hour = pd.Timestamp(hours.min())
    pools: dict[pd.Timestamp, dict[str, tuple[int, float]]] = {}
    for hour in hours:
        hour = pd.Timestamp(hour)
        current_start = hour - pd.Timedelta(hours=current_hours)
        baseline_start = current_start - pd.Timedelta(hours=baseline_hours)
        available_start = max(first_hour, baseline_start)
        available_hours = (current_start - available_start).total_seconds() / 3600.0
        if available_hours < min_baseline_hours:
            pools[hour] = {}
            continue

        current = entity_events[
            (entity_events.time >= current_start) & (entity_events.time < hour)
        ].entity_id.value_counts()
        baseline = entity_events[
            (entity_events.time >= available_start) & (entity_events.time < current_start)
        ].entity_id.value_counts()
        bursts = {}
        for entity_id, count in current.items():
            count = int(count)
            if count < min_current:
                continue
            expected = float(baseline.get(entity_id, 0)) * current_hours / available_hours
            if count >= max(float(min_current), burst_ratio * expected):
                ratio = count / expected if expected > 0 else float("inf")
                bursts[str(entity_id)] = (count, ratio)
        pools[hour] = bursts
    return pools


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--context-output",
        default="data/processed/zeitgeist_context_causal_hourly.parquet",
    )
    parser.add_argument(
        "--targets-output",
        default="data/processed/targets_causal_zeitgeist.parquet",
    )
    parser.add_argument("--current-hours", type=float, default=6.0)
    parser.add_argument("--baseline-hours", type=float, default=24.0)
    parser.add_argument("--min-baseline-hours", type=float, default=6.0)
    parser.add_argument("--burst-ratio", type=float, default=3.0)
    parser.add_argument("--min-current", type=int, default=2)
    parser.add_argument("--topn", type=int, default=15)
    parser.add_argument("--news-age-hours", type=float, default=24.0)
    args = parser.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"]))
    news = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    first_seen = pd.read_parquet(ppath(paths["news_first_seen_parquet"]))
    targets = pd.read_parquet(ppath(paths["targets_parquet"]))

    metadata = news[["news_id", "entity_ids"]].merge(
        first_seen[["news_id", "first_seen_time"]], on="news_id", how="inner"
    )
    metadata["first_seen_time"] = pd.to_datetime(metadata["first_seen_time"])
    event_rows = [
        (row.first_seen_time, entity_id)
        for row in metadata.itertuples(index=False)
        for entity_id in _entities(row.entity_ids)
    ]
    entity_events = pd.DataFrame(event_rows, columns=["time", "entity_id"])
    hours = pd.DatetimeIndex(behaviors.time).floor("h").unique().sort_values()
    pools = build_hourly_bursts(
        entity_events,
        hours,
        current_hours=args.current_hours,
        baseline_hours=args.baseline_hours,
        min_baseline_hours=args.min_baseline_hours,
        burst_ratio=args.burst_ratio,
        min_current=args.min_current,
    )

    labels = load_entity_labels(cfg)
    context_rows = []
    for hour in hours:
        burst = pools[pd.Timestamp(hour)]
        ranked = sorted(burst.items(), key=lambda item: (item[1][0], item[1][1]), reverse=True)
        parts = []
        for entity_id, (count, ratio) in ranked[: args.topn]:
            ratio_text = "inf" if ratio == float("inf") else f"{ratio:.1f}x"
            parts.append(f"{labels.get(entity_id, entity_id)} ({count} new stories, {ratio_text})")
        text = (
            f"Burst events/entities in the {args.current_hours:g} hours before this hour: "
            + "; ".join(parts)
            if parts
            else ""
        )
        context_rows.append({
            "hour_bucket": pd.Timestamp(hour),
            "n_burst": len(burst),
            "context_text": text,
            "is_empty": not bool(text),
        })
    context = pd.DataFrame(context_rows)

    entities_of = {
        str(row.news_id): set(_entities(row.entity_ids)) for row in news.itertuples(index=False)
    }
    first_seen_of = {
        str(row.news_id): pd.Timestamp(row.first_seen_time)
        for row in first_seen.itertuples(index=False)
    }
    target_by_impression = targets.set_index("impression_id", drop=False)
    new_targets = []
    applicable = []
    for row in behaviors.itertuples(index=False):
        impression_id = int(row.impression_id)
        hour = pd.Timestamp(row.time).floor("h")
        burst_entities = set(pools.get(hour, {}))
        hits = []
        for news_id, clicked in parse_impressions(row.impressions):
            if clicked != 1 or not burst_entities.intersection(entities_of.get(news_id, set())):
                continue
            seen = first_seen_of.get(news_id)
            if seen is None:
                continue
            age = (pd.Timestamp(row.time) - seen).total_seconds() / 3600.0
            if 0.0 <= age < args.news_age_hours:
                hits.append(news_id)
        new_targets.append((impression_id, hits))
        applicable.append((impression_id, bool(burst_entities)))

    hit_of = dict(new_targets)
    applicable_of = dict(applicable)
    targets = target_by_impression.reset_index(drop=True)
    targets["zeitgeist_target"] = targets.impression_id.map(hit_of).map(
        lambda value: value if isinstance(value, list) else []
    )
    targets["zeitgeist_applicable"] = targets.impression_id.map(applicable_of).fillna(False)

    context_path = ppath(args.context_output)
    targets_path = ppath(args.targets_output)
    context_path.parent.mkdir(parents=True, exist_ok=True)
    targets_path.parent.mkdir(parents=True, exist_ok=True)
    context.to_parquet(context_path, index=False)
    targets.to_parquet(targets_path, index=False)

    target_count = int(targets.zeitgeist_target.map(len).sum())
    hit_rows = int((targets.zeitgeist_target.map(len) > 0).sum())
    print(f"context: {context_path} ({(~context.is_empty).sum()}/{len(context)} non-empty hours)")
    print(f"targets: {targets_path} ({target_count} targets across {hit_rows} impressions)")


if __name__ == "__main__":
    main()
