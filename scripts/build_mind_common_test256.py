#!/usr/bin/env python3
"""Build matched old/new MIND test sets from one deterministic 256-row manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


INTENTS = ("personalized", "exploratory", "trending", "zeitgeist")
KEYS = ("anchor_impression_id", "user_id", "intent")


def load_shards(directory: Path) -> pd.DataFrame:
    paths = sorted(directory.glob("test-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No test shards found in {directory}")
    return pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)


def add_keys(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for key in KEYS:
        frame[key] = frame.extra_info.map(lambda value, key=key: value[key])
    return frame


def normalized_ground_truth(frame: pd.DataFrame) -> pd.Series:
    def normalize(value: dict) -> str:
        parsed = json.loads(value["ground_truth"])
        parsed.pop("dynamic_intent_max_position", None)
        return json.dumps(parsed, sort_keys=True)

    return frame.reward_model.map(normalize)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-dir", type=Path, required=True)
    parser.add_argument("--new-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rows-per-intent", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260714)
    args = parser.parse_args()

    old = add_keys(load_shards(args.old_dir))
    new = add_keys(load_shards(args.new_dir))
    if old.duplicated(list(KEYS)).any() or new.duplicated(list(KEYS)).any():
        raise ValueError("Evaluation keys are not unique")

    old_indexed = old.set_index(list(KEYS), drop=False)
    common = new.merge(old[list(KEYS)], on=list(KEYS), how="inner")
    samples = []
    for offset, intent in enumerate(INTENTS):
        group = common[common.intent == intent]
        if len(group) < args.rows_per_intent:
            raise ValueError(f"Only {len(group)} common rows for {intent}")
        samples.append(group.sample(args.rows_per_intent, random_state=args.seed + offset))
    new_sample = pd.concat(samples, ignore_index=True)

    keys = [tuple(row) for row in new_sample[list(KEYS)].itertuples(index=False, name=None)]
    old_sample = old_indexed.loc[keys].reset_index(drop=True)
    if list(old_sample[list(KEYS)].itertuples(index=False, name=None)) != keys:
        raise AssertionError("Old prompt rows do not follow the common manifest")
    old_native_ground_truth = normalized_ground_truth(old_sample)
    new_ground_truth = normalized_ground_truth(new_sample).reset_index(drop=True)
    native_target_difference_rows = int((old_native_ground_truth != new_ground_truth).sum())

    # Compare policies on one protocol: preserve each version's prompt, but use the
    # current causal target/candidate definition for every scored output.
    old_sample["reward_model"] = new_sample.reward_model.to_list()
    old_sample["extra_info"] = new_sample.extra_info.to_list()

    manifest = new_sample[list(KEYS)].copy()
    manifest.insert(0, "eval_id", [f"test-{index:04d}" for index in range(len(manifest))])
    old_sample.insert(0, "eval_id", manifest.eval_id)
    new_sample.insert(0, "eval_id", manifest.eval_id)
    old_sample = old_sample.drop(columns=list(KEYS))
    new_sample = new_sample.drop(columns=list(KEYS))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.csv"
    old_path = args.output_dir / "old_prompt_test_256.parquet"
    new_path = args.output_dir / "intent_causal_test_256.parquet"
    manifest.to_csv(manifest_path, index=False)
    old_sample.to_parquet(old_path, index=False)
    new_sample.to_parquet(new_path, index=False)

    summary = {
        "rows": len(manifest),
        "rows_per_intent": manifest.intent.value_counts().sort_index().to_dict(),
        "seed": args.seed,
        "scoring_protocol": "current causal target/candidate pool for both prompt variants",
        "old_native_target_difference_rows": native_target_difference_rows,
        "artifacts": {
            path.name: sha256(path) for path in (manifest_path, old_path, new_path)
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
