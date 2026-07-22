#!/usr/bin/env python3
"""Build a deterministic, intent-balanced MIND GRPO training manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


INTENTS = ("personalized", "exploratory", "trending", "zeitgeist")
import os
if os.environ.get("MANIFEST_INTENTS"):
    INTENTS = tuple(os.environ["MANIFEST_INTENTS"].split(","))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--val_rows_per_intent", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size % len(INTENTS):
        raise ValueError("batch_size must be divisible by the number of intents")

    paths = sorted(args.input_dir.glob("train-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no train shards in {args.input_dir}")
    frames = []
    offset = 0
    for shard_index, path in enumerate(paths):
        frame = pd.read_parquet(path)
        frame["_dataset_index"] = np.arange(offset, offset + len(frame), dtype=np.int64)
        frame["_source_shard"] = shard_index
        frame["_source_row"] = np.arange(len(frame), dtype=np.int64)
        frames.append(frame)
        offset += len(frame)
    data = pd.concat(frames, ignore_index=True)
    data["_intent"] = data["extra_info"].map(lambda value: str(value["intent"]))

    per_intent_per_batch = args.batch_size // len(INTENTS)
    required_per_intent = args.steps * per_intent_per_batch
    rng = np.random.default_rng(args.seed)
    selected: dict[str, pd.DataFrame] = {}
    for intent in INTENTS:
        candidates = data[data["_intent"] == intent]
        if len(candidates) < required_per_intent:
            raise ValueError(f"{intent} has {len(candidates)} rows, need {required_per_intent}")
        positions = rng.choice(len(candidates), size=required_per_intent, replace=False)
        selected[intent] = candidates.iloc[positions].reset_index(drop=True)

    ordered_rows = []
    manifest_rows = []
    manifest_index = 0
    for batch_index in range(args.steps):
        start = batch_index * per_intent_per_batch
        end = start + per_intent_per_batch
        for intent in INTENTS:
            for intent_slot, (_, source_row) in enumerate(selected[intent].iloc[start:end].iterrows()):
                row = source_row.drop(labels=["_dataset_index", "_source_shard", "_source_row", "_intent"]).to_dict()
                ground_truth = json.loads(row["reward_model"]["ground_truth"])
                trace = {
                    "manifest_index": manifest_index,
                    "dataset_index": int(source_row["_dataset_index"]),
                    "source_shard": int(source_row["_source_shard"]),
                    "source_row": int(source_row["_source_row"]),
                    "planned_batch": batch_index,
                    "intent_slot": intent_slot,
                }
                ground_truth.update(trace)
                reward_model = dict(row["reward_model"])
                reward_model["ground_truth"] = json.dumps(ground_truth)
                row["reward_model"] = reward_model
                extra_info = dict(row["extra_info"])
                extra_info.update(trace)
                row["extra_info"] = extra_info
                ordered_rows.append(row)
                manifest_rows.append({
                    **trace,
                    "intent": intent,
                    "user_id": ground_truth.get("user_id", ""),
                    "anchor_impression_id": ground_truth.get("anchor_impression_id", ground_truth.get("target_item", "")),
                })
                manifest_index += 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = args.output_dir / "train-00000.parquet"
    val_path = args.output_dir / "val-00000.parquet"
    manifest_path = args.output_dir / "sample_manifest.csv"
    pd.DataFrame(ordered_rows).to_parquet(parquet_path, index=False)

    val_paths = sorted(args.input_dir.glob("val-*.parquet"))
    if not val_paths:
        raise FileNotFoundError(f"no validation shards in {args.input_dir}")
    val_data = pd.concat([pd.read_parquet(path) for path in val_paths], ignore_index=True)
    val_data["_intent"] = val_data["extra_info"].map(lambda value: str(value["intent"]))
    val_selected: dict[str, pd.DataFrame] = {}
    for intent in INTENTS:
        candidates = val_data[val_data["_intent"] == intent]
        if len(candidates) < int(args.val_rows_per_intent):
            raise ValueError(
                f"validation {intent} has {len(candidates)} rows, need {args.val_rows_per_intent}"
            )
        positions = rng.choice(len(candidates), size=int(args.val_rows_per_intent), replace=False)
        val_selected[intent] = candidates.iloc[positions].reset_index(drop=True)
    val_rows = []
    for slot in range(int(args.val_rows_per_intent)):
        for intent in INTENTS:
            row = val_selected[intent].iloc[slot].drop(labels=["_intent"]).to_dict()
            extra_info = dict(row["extra_info"])
            extra_info.update({"eval_index": len(val_rows), "intent_slot": slot})
            row["extra_info"] = extra_info
            val_rows.append(row)
    pd.DataFrame(val_rows).to_parquet(val_path, index=False)
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    summary = {
        "input_dir": str(args.input_dir.resolve()),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "rows": len(ordered_rows),
        "rows_per_intent": required_per_intent,
        "val_rows": len(val_rows),
        "val_rows_per_intent": int(args.val_rows_per_intent),
        "intent_order_per_batch": list(INTENTS),
        "parquet_sha256": sha256(parquet_path),
        "val_parquet_sha256": sha256(val_path),
        "manifest_sha256": sha256(manifest_path),
    }
    (args.output_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
