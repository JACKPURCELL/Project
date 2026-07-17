#!/usr/bin/env python3
"""Plot the candidate-aware per-intent next-1 GRPO run."""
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
    return [
        sum(values[max(0, index - window + 1) : index + 1]) / min(index + 1, window)
        for index in range(len(values))
    ]


def load(path: Path) -> tuple[list[dict], list[dict]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    train = [record for record in records if "critic/score/mean" in record["data"]]
    val = [
        record
        for record in records
        if "val-core/mind_candidate_aware_personalized/reward/mean@1" in record["data"]
    ]
    return train, val


def val_intent(data: dict, intent: str, metric: str) -> float:
    return float(data[f"val-aux/mind_candidate_aware_{intent}/{metric}/mean@1"])


def val_macro(data: dict, metric: str) -> float:
    return sum(val_intent(data, intent, metric) for intent in INTENTS) / len(INTENTS)


def val_reward_macro(data: dict) -> float:
    return sum(
        float(data[f"val-core/mind_candidate_aware_{intent}/reward/mean@1"])
        for intent in INTENTS
    ) / len(INTENTS)


def plot(train: list[dict], val: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    train_steps = [record["step"] for record in train]
    train_reward = [float(record["data"]["critic/score/mean"]) for record in train]
    axes[0, 0].plot(
        train_steps, train_reward, color="#7F8C8D", alpha=0.35, linewidth=0.9, label="Batch reward"
    )
    axes[0, 0].plot(
        train_steps,
        moving_average(train_reward, 10),
        color="#176B87",
        linewidth=2.2,
        label="10-step mean",
    )
    axes[0, 0].set(title="Training Reward", xlabel="GRPO step", ylabel="Reward")
    axes[0, 0].legend(frameon=False)

    val_steps = [record["step"] for record in val]
    macro_reward = [val_reward_macro(record["data"]) for record in val]
    macro_ndcg = [val_macro(record["data"], "retrieval_reward") for record in val]
    macro_recall5 = [val_macro(record["data"], "recall@5") for record in val]
    axes[0, 1].plot(val_steps, macro_reward, marker="o", linewidth=1.8, label="Mixed reward")
    axes[0, 1].plot(val_steps, macro_ndcg, marker="s", linewidth=1.8, label="NDCG@10")
    axes[0, 1].plot(val_steps, macro_recall5, marker="^", linewidth=1.5, label="Recall@5")
    best_index = max(range(len(macro_ndcg)), key=macro_ndcg.__getitem__)
    axes[0, 1].scatter(
        val_steps[best_index], macro_ndcg[best_index], s=65, color="#B23A48", zorder=5
    )
    axes[0, 1].annotate(
        f"best NDCG {macro_ndcg[best_index]:.4f} @ {val_steps[best_index]}",
        (val_steps[best_index], macro_ndcg[best_index]),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=9,
    )
    axes[0, 1].set(title="Fixed Validation (Macro)", xlabel="GRPO step", ylabel="Metric")
    axes[0, 1].legend(frameon=False, ncol=3)

    for intent in INTENTS:
        values = [val_intent(record["data"], intent, "retrieval_reward") for record in val]
        axes[1, 0].plot(
            val_steps,
            values,
            marker="o",
            markersize=4,
            linewidth=1.6,
            color=COLORS[intent],
            label=intent.title(),
        )
    axes[1, 0].set(title="Validation NDCG@10 by Intent", xlabel="GRPO step", ylabel="NDCG@10")
    axes[1, 0].legend(frameon=False, ncol=2)

    pg_loss = [float(record["data"]["actor/pg_loss"]) for record in train]
    kl_loss = [float(record["data"]["actor/kl_loss"]) for record in train]
    axes[1, 1].plot(
        train_steps, moving_average(pg_loss, 10), color="#7A5195", linewidth=1.8, label="PG loss"
    )
    axes[1, 1].axhline(0, color="#555555", linewidth=0.7)
    axes[1, 1].set(title="Actor Optimization (10-step mean)", xlabel="GRPO step", ylabel="PG loss")
    kl_axis = axes[1, 1].twinx()
    kl_axis.plot(
        train_steps, moving_average(kl_loss, 10), color="#E76F51", linewidth=1.8, label="KL loss"
    )
    kl_axis.set_ylabel("KL loss")
    lines = axes[1, 1].get_lines()[:1] + kl_axis.get_lines()
    axes[1, 1].legend(lines, [line.get_label() for line in lines], frameon=False, loc="upper left")

    for axis in axes.flat:
        axis.grid(alpha=0.2)
    fig.suptitle(f"MIND Candidate-Aware Per-Intent Next-1 GRPO (step {train_steps[-1]})", fontsize=15)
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
        raise RuntimeError("training or validation records are missing")
    plot(train, val, args.output)
    print(f"train_steps={len(train)} val_points={len(val)} output={args.output}")


if __name__ == "__main__":
    main()
