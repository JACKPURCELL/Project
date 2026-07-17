"""Plot Amazon semantic GRPO train and fixed-validation metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def series(rows: list[dict], key: str) -> tuple[list[int], list[float]]:
    points = [(int(row["step"]), float(row["data"][key])) for row in rows if key in row["data"]]
    return [x for x, _ in points], [y for _, y in points]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.jsonl.read_text().splitlines() if line.strip()]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    train_metrics = {
        "critic/score/mean": "Train total reward",
        "critic/score/max": "Train reward max",
        "critic/score/min": "Train reward min",
    }
    for key, label in train_metrics.items():
        x, y = series(rows, key)
        axes[0, 0].plot(x, y, label=label, linewidth=1.5)
    axes[0, 0].set(title="Training Reward", xlabel="Step", ylabel="Reward")
    axes[0, 0].legend()

    val_metrics = {
        "val-aux/amazon_semantic_rl/ndcg@2000/mean@1": "NDCG@2000",
        "val-aux/amazon_semantic_rl/semantic_reward/mean@1": "Semantic reward",
        "val-core/amazon_semantic_rl/reward/mean@1": "Total reward",
    }
    for key, label in val_metrics.items():
        x, y = series(rows, key)
        axes[0, 1].plot(x, y, marker="o", label=label, linewidth=1.5)
    axes[0, 1].set(title="Fixed Validation Reward", xlabel="Step", ylabel="Value")
    axes[0, 1].legend()

    recall_metrics = {
        "val-aux/amazon_semantic_rl/recall@50/mean@1": "Recall@50",
        "val-aux/amazon_semantic_rl/recall@200/mean@1": "Recall@200",
        "val-aux/amazon_semantic_rl/recall@1000/mean@1": "Recall@1000",
        "val-aux/amazon_semantic_rl/recall@2000/mean@1": "Recall@2000",
    }
    for key, label in recall_metrics.items():
        x, y = series(rows, key)
        axes[1, 0].plot(x, y, marker="o", label=label, linewidth=1.5)
    axes[1, 0].set(title="Fixed Validation Recall", xlabel="Step", ylabel="Recall")
    axes[1, 0].legend()

    loss_metrics = {
        "actor/pg_loss": "Policy-gradient loss",
        "actor/kl_loss": "KL loss",
        "actor/loss": "Actor total loss",
    }
    for key, label in loss_metrics.items():
        x, y = series(rows, key)
        axes[1, 1].plot(x, y, label=label, linewidth=1.2)
    axes[1, 1].set(title="Actor Loss", xlabel="Step", ylabel="Loss")
    axes[1, 1].legend()

    for axis in axes.flat:
        axis.grid(alpha=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(args.output)


if __name__ == "__main__":
    main()
