#!/usr/bin/env python3
"""Plot Amazon paper-style GRPO JSONL logs."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt  # noqa: E402


VAL_PREFIX = "val-aux/amazon_paper_seq_rl/"
VAL_CORE = "val-core/amazon_paper_seq_rl/reward/mean@1"


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def val_metric(data: dict[str, Any], name: str) -> float | None:
    key = f"{VAL_PREFIX}{name}/mean@1"
    value = data.get(key)
    return None if value is None else float(value)


def split_metrics(rows: list[dict[str, Any]]) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    train: list[dict[str, float]] = []
    val: list[dict[str, float]] = []
    for row in rows:
        step = int(row.get("step", -1))
        data = row.get("data") or {}
        if VAL_CORE in data:
            val.append({
                "step": float(step),
                "score": float(data.get(VAL_CORE, 0.0)),
                "retrieval_reward": val_metric(data, "retrieval_reward") or 0.0,
                "component_reward": val_metric(data, "component_reward") or 0.0,
                "best_component_ndcg": val_metric(data, "best_component_ndcg") or 0.0,
                "top_component_ndcg": val_metric(data, "top_component_ndcg") or 0.0,
                "mean_component_ndcg": val_metric(data, "mean_component_ndcg") or 0.0,
                "component_count": val_metric(data, "component_count") or 0.0,
                "component_gate": val_metric(data, "component_gate") or 0.0,
                "useful_component_rate": val_metric(data, "useful_component_rate") or 0.0,
                "noisy_component_rate": val_metric(data, "noisy_component_rate") or 0.0,
                "format_reward": val_metric(data, "format_reward") or 0.0,
                "parse_success": val_metric(data, "parse_success") or 0.0,
                "recall@10": val_metric(data, "recall@10") or 0.0,
                "recall@50": val_metric(data, "recall@50") or 0.0,
                "ndcg@10": val_metric(data, "ndcg@10") or 0.0,
                "ndcg@50": val_metric(data, "ndcg@50") or 0.0,
            })
        if "critic/rewards/mean" in data:
            train.append({
                "step": float(step),
                "reward": float(data.get("critic/rewards/mean", 0.0)),
                "pg_loss": float(data.get("actor/pg_loss", 0.0)),
                "kl_loss": float(data.get("actor/kl_loss", 0.0)),
                "actor_loss": float(data.get("actor/loss", 0.0)),
                "response_clip": float(data.get("response_length/clip_ratio", 0.0)),
                "time_per_step": float(data.get("perf/time_per_step", 0.0)),
            })
    return train, val


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(train: list[dict[str, float]], val: list[dict[str, float]], out_prefix: Path) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    if train:
        xs = [r["step"] for r in train]
        axes[0, 0].plot(xs, [r["reward"] for r in train], label="train reward")
        axes[0, 0].set_title("Train Reward")
        axes[0, 0].set_xlabel("step")
        axes[0, 0].grid(alpha=0.25)

        axes[0, 1].plot(xs, [r["pg_loss"] for r in train], label="pg_loss")
        axes[0, 1].plot(xs, [r["kl_loss"] for r in train], label="kl_loss")
        axes[0, 1].plot(xs, [r["actor_loss"] for r in train], label="actor_loss")
        axes[0, 1].set_title("Actor Loss")
        axes[0, 1].set_xlabel("step")
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.25)

        axes[1, 1].plot(xs, [r["response_clip"] for r in train], label="response clip")
        axes[1, 1].set_title("Response Clip Ratio")
        axes[1, 1].set_xlabel("step")
        axes[1, 1].grid(alpha=0.25)

    if val:
        xs = [r["step"] for r in val]
        axes[1, 0].plot(xs, [r["retrieval_reward"] for r in val], marker="o", label="NDCG@1000 reward")
        axes[1, 0].plot(xs, [r["score"] for r in val], marker="o", label="score")
        axes[1, 0].plot(xs, [r["parse_success"] for r in val], marker="o", label="parse")
        if any(r.get("component_reward", 0.0) for r in val):
            axes[1, 0].plot(xs, [r["component_reward"] for r in val], marker="o", label="component reward")
        axes[1, 0].set_title("Validation")
        axes[1, 0].set_xlabel("step")
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.25)

        ax2 = axes[1, 1].twinx()
        ax2.plot(xs, [r["recall@50"] for r in val], marker="s", color="tab:green", label="R@50")
        ax2.plot(xs, [r["ndcg@50"] for r in val], marker="s", color="tab:red", label="N@50")
        ax2.legend(loc="lower right")

    fig.suptitle("Amazon Beauty Sequential GRPO")
    fig.savefig(out_prefix.with_suffix(".png"), dpi=180)
    fig.savefig(out_prefix.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()

    rows = load_rows(Path(args.log))
    train, val = split_metrics(rows)
    out_prefix = Path(args.out_prefix)
    write_csv(out_prefix.with_name(out_prefix.name + "_train.csv"), train)
    write_csv(out_prefix.with_name(out_prefix.name + "_val.csv"), val)
    plot(train, val, out_prefix)
    print(f"train_rows={len(train)} val_rows={len(val)} out={out_prefix}")


if __name__ == "__main__":
    main()
