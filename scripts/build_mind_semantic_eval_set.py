#!/usr/bin/env python
"""Create a deterministic, source-balanced MIND semantic evaluation set."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SOURCES = ("personalized", "exploratory", "trending", "zeitgeist")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260711)
    args = parser.parse_args()

    paths = sorted(args.data_dir.glob("val-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no validation shards in {args.data_dir}")
    val = pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)
    parts = []
    for offset, source in enumerate(SOURCES):
        group = val[val.data_source == f"mind_semantic_{source}"]
        if len(group) < args.per_source:
            raise ValueError(f"{source} has only {len(group)} validation rows")
        parts.append(group.sample(n=args.per_source, random_state=args.seed + offset))
    sample = pd.concat(parts, ignore_index=True)
    sample.insert(0, "eval_id", [f"mind-intent-retrieval-{i:04d}" for i in range(len(sample))])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(args.output, index=False, engine="pyarrow", row_group_size=len(sample))
    print(f"wrote {len(sample)} rows to {args.output}")
    print(sample.data_source.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
