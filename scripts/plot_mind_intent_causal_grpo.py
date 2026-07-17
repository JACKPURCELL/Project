#!/usr/bin/env python3
"""Plot the live MIND intent-specific semantic GRPO run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt  # noqa: E402


INTENTS = ("personalized", "exploratory", "trending", "zeitgeist")
COLORS = {
    "personalized": "#176B87",
    "exploratory": "#7A5195",
    "trending": "#E76F51",
    "zeitgeist": "#2A9D8F",
}


def moving_average(values: list[float], window: int) -> list[float]:
    return [sum(values[max(0, i - window + 1) : i + 1]) / min(i + 1, window) for i in range(len(values))]


def load(path: Path) -> tuple[list[dict], list[dict]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    train = [record for record in records if "critic/score/mean" in record["data"]]
    val = [record for record in records if any(key.startswith("val-core/") for key in record["data"])]
    return train, val


def val_macro(data: dict, metric: str) -> float:
    values = [data[f"val-aux/mind_semantic_{intent}/{metric}/mean@1"] for intent in INTENTS]
    return sum(values) / len(values)


def plot(train: list[dict], val: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    train_steps = [record["step"] for record in train]
    rewards = [record["data"]["critic/score/mean"] for record in train]
    axes[0, 0].plot(train_steps, rewards, color="#7F8C8D", alpha=0.25, linewidth=0.8, label="Batch reward")
    axes[0, 0].plot(train_steps, moving_average(rewards, 20), color="#176B87", linewidth=2.2, label="20-step mean")
    axes[0, 0].set(title="Training Reward", xlabel="GRPO step", ylabel="Total reward")
    axes[0, 0].legend(frameon=False)

    val_steps = [record["step"] for record in val]
    macro = {
        metric: [val_macro(record["data"], metric) for record in val]
        for metric in ("ndcg@10", "recall@5", "recall@10")
    }
    axes[0, 1].plot(val_steps, macro["ndcg@10"], marker="o", linewidth=1.8, color="#176B87", label="NDCG@10")
    axes[0, 1].plot(val_steps, macro["recall@5"], marker="s", linewidth=1.5, color="#E76F51", label="Recall@5")
    axes[0, 1].plot(val_steps, macro["recall@10"], marker="^", linewidth=1.5, color="#2A9D8F", label="Recall@10")
    best_index = max(range(len(macro["ndcg@10"])), key=macro["ndcg@10"].__getitem__)
    axes[0, 1].scatter(val_steps[best_index], macro["ndcg@10"][best_index], s=65, color="#B23A48", zorder=5)
    axes[0, 1].annotate(
        f"best {macro['ndcg@10'][best_index]:.4f} @ {val_steps[best_index]}",
        (val_steps[best_index], macro["ndcg@10"][best_index]),
        xytext=(8, 10), textcoords="offset points", fontsize=9,
    )
    axes[0, 1].set(title="Validation Retrieval", xlabel="GRPO step", ylabel="Metric")
    axes[0, 1].legend(frameon=False, ncol=3)

    for intent in INTENTS:
        values = [record["data"][f"val-aux/mind_semantic_{intent}/ndcg@10/mean@1"] for record in val]
        axes[1, 0].plot(val_steps, values, marker="o", markersize=3.5, linewidth=1.5, color=COLORS[intent], label=intent.title())
    axes[1, 0].set(title="Validation NDCG@10 by Intent", xlabel="GRPO step", ylabel="NDCG@10")
    axes[1, 0].legend(frameon=False, ncol=2)

    pg_loss = [record["data"]["actor/pg_loss"] for record in train]
    kl_loss = [record["data"]["actor/kl_loss"] for record in train]
    axes[1, 1].plot(train_steps, moving_average(pg_loss, 20), color="#7A5195", linewidth=1.8, label="PG loss (20-step mean)")
    axes[1, 1].axhline(0, color="#555555", linewidth=0.7)
    axes[1, 1].set(title="Actor Optimization", xlabel="GRPO step", ylabel="PG loss")
    kl_axis = axes[1, 1].twinx()
    kl_axis.plot(train_steps, moving_average(kl_loss, 20), color="#E76F51", linewidth=1.8, label="KL loss (20-step mean)")
    kl_axis.set_ylabel("KL loss")
    lines = axes[1, 1].get_lines()[:1] + kl_axis.get_lines()
    axes[1, 1].legend(lines, [line.get_label() for line in lines], frameon=False, loc="upper left")

    for axis in axes.flat:
        axis.grid(alpha=0.2)
    fig.suptitle(f"MIND Intent-Specific Semantic GRPO (through step {train_steps[-1]})", fontsize=15)
    fig.savefig(output, dpi=180)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train, val = load(args.log)
    if not train or not val:
        raise RuntimeError("Training or validation records are missing")
    plot(train, val, args.output)
    print(f"train_steps={len(train)} val_points={len(val)} output={args.output}")


if __name__ == "__main__":
    main()
