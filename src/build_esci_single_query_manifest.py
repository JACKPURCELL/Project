#!/usr/bin/env python3
"""Build the ESCI single-query (H1 ablation) training manifest.

Matched to the multi-intent manifest on everything that costs compute: the same batch size, the
same number of optimizer steps, and the SAME set of search queries. Where the multi-intent run
spends its 3 slots per query on three per-intent descriptions, this run spends them on three passes
over the same query with one blended description — identical query coverage and identical gradient
steps, so the only difference is decomposition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=Path, default=Path("data/processed/esci_single_query"))
    ap.add_argument("--multi_manifest", type=Path,
                    default=Path("data/processed/esci_multi_intent_balanced_400/train-00000.parquet"),
                    help="use exactly the query set the multi-intent run trains on")
    ap.add_argument("--output_dir", type=Path,
                    default=Path("data/processed/esci_single_query_balanced_400"))
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--val_rows", type=int, default=96)
    ap.add_argument("--seed", type=int, default=20260727)
    args = ap.parse_args()

    train = pd.concat([pd.read_parquet(p) for p in sorted(args.input_dir.glob("train-*.parquet"))],
                      ignore_index=True)
    train["_qid"] = train["extra_info"].map(lambda v: str(v["query_id"]))
    by_qid = {qid: idx for idx, qid in enumerate(train["_qid"])}

    multi = pd.read_parquet(args.multi_manifest, columns=["extra_info"])
    wanted = list(dict.fromkeys(str(v["query_id"]) for v in multi["extra_info"]))
    wanted = [q for q in wanted if q in by_qid]
    print(f"multi-intent run covers {len(wanted)} queries present here", flush=True)

    total = args.steps * args.batch_size
    rng = np.random.default_rng(args.seed)
    order: list[int] = []
    while len(order) < total:
        shuffled = list(wanted)
        rng.shuffle(shuffled)
        order.extend(by_qid[q] for q in shuffled)
    order = order[:total]

    rows = []
    for manifest_index, source_row in enumerate(order):
        row = train.iloc[source_row].drop(labels=["_qid"]).to_dict()
        trace = {"manifest_index": manifest_index, "source_row": int(source_row),
                 "planned_batch": manifest_index // args.batch_size}
        gt = json.loads(row["reward_model"]["ground_truth"])
        gt.update(trace)
        reward_model = dict(row["reward_model"])
        reward_model["ground_truth"] = json.dumps(gt)
        row["reward_model"] = reward_model
        row["extra_info"] = {**dict(row["extra_info"]), **trace}
        rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train-00000.parquet"
    val_path = args.output_dir / "val-00000.parquet"
    pd.DataFrame(rows).to_parquet(train_path, index=False)

    val = pd.concat([pd.read_parquet(p) for p in sorted(args.input_dir.glob("valid-*.parquet"))],
                    ignore_index=True)
    positions = rng.choice(len(val), size=min(args.val_rows, len(val)), replace=False)
    val_rows = []
    for eval_index, position in enumerate(sorted(positions.tolist())):
        row = val.iloc[position].to_dict()
        row["extra_info"] = {**dict(row["extra_info"]), "eval_index": eval_index}
        val_rows.append(row)
    pd.DataFrame(val_rows).to_parquet(val_path, index=False)

    summary = {"steps": args.steps, "batch_size": args.batch_size, "rows": len(rows),
               "distinct_queries": len(wanted), "val_rows": len(val_rows),
               "train_sha256": sha256(train_path), "val_sha256": sha256(val_path)}
    (args.output_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
