#!/usr/bin/env python3
"""Create meeting-ready figures from fixed MIND evaluation artifacts."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports/figures"
INTENTS = ("personalized", "exploratory", "trending", "zeitgeist")
LABELS = ("Personalized", "Exploratory", "Trending", "Zeitgeist")


def load_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def rolling(values: pd.Series, window: int = 20) -> pd.Series:
    return values.rolling(window=window, min_periods=1).mean()


def initial_success() -> None:
    train = pd.read_csv(ROOT / "reports/figures/mind_semantic_qwen3_4b_v3_reward_train.csv")
    base = load_json("reports/mind_semantic_qwen_base_fixed256/summary.json")
    grpo = load_json("reports/mind_semantic_qwen_step375_fixed256/summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    axes[0].plot(train.step, train.reward, color="#a7b0b5", alpha=0.30, linewidth=0.8, label="Batch reward")
    smooth = rolling(train.reward)
    axes[0].plot(train.step, smooth, color="#176b87", linewidth=2.4, label="20-step mean")
    start = float(smooth.iloc[19])
    end = float(smooth.iloc[-1])
    axes[0].scatter([train.step.iloc[19], train.step.iloc[-1]], [start, end], color="#176b87", s=32, zorder=3)
    axes[0].annotate(f"{start:.3f}", (train.step.iloc[19], start), xytext=(8, 9), textcoords="offset points")
    axes[0].annotate(f"{end:.3f}", (train.step.iloc[-1], end), xytext=(-38, 9), textcoords="offset points")
    axes[0].set(title="Direct GRPO Training Reward", xlabel="GRPO step", ylabel="Total reward")
    axes[0].grid(alpha=0.22)
    axes[0].legend(frameon=False, loc="lower right")

    x = np.arange(len(INTENTS))
    width = 0.34
    base_values = [base["per_intent"][intent]["ndcg@10"] for intent in INTENTS]
    grpo_values = [grpo["per_intent"][intent]["ndcg@10"] for intent in INTENTS]
    bars_base = axes[1].bar(x - width / 2, base_values, width, color="#9ba7ad", label="Qwen base")
    bars_grpo = axes[1].bar(x + width / 2, grpo_values, width, color="#ef8354", label="GRPO step 375")
    axes[1].bar_label(bars_base, fmt="%.3f", padding=3, fontsize=8)
    axes[1].bar_label(bars_grpo, fmt="%.3f", padding=3, fontsize=8)
    axes[1].set_xticks(x, LABELS)
    axes[1].set_ylim(0, 0.52)
    axes[1].set(title="Fixed-256 NDCG@10", ylabel="NDCG@10")
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].text(
        0.5,
        0.98,
        "Gray: Qwen base     Orange: GRPO step 375",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="#4b5357",
    )

    fig.suptitle("Initial Proof of Concept: No-SFT Direct GRPO")
    output = FIGURES / "mind_group_meeting_initial_success.png"
    fig.savefig(output, dpi=200)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def latest_comparison() -> None:
    qwen = load_json("reports/mind_three_version_test256/reward_v2_step375_last/greedy/summary.json")
    sonnet = load_json("reports/mind_three_version_test256/sonnet_4_6/greedy/summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)
    metrics = ("ndcg@10", "recall@5", "recall@10")
    metric_labels = ("NDCG@10", "Recall@5", "Recall@10")
    x = np.arange(len(metrics))
    width = 0.34
    qwen_values = [qwen["overall"][metric] for metric in metrics]
    sonnet_values = [sonnet["overall"][metric] for metric in metrics]
    qwen_bars = axes[0].bar(x - width / 2, qwen_values, width, color="#176b87", label="Qwen GRPO step 375")
    sonnet_bars = axes[0].bar(x + width / 2, sonnet_values, width, color="#ef8354", label="Claude Sonnet 4.6")
    axes[0].bar_label(qwen_bars, fmt="%.3f", padding=3, fontsize=9)
    axes[0].bar_label(sonnet_bars, fmt="%.3f", padding=3, fontsize=9)
    axes[0].set_xticks(x, metric_labels)
    axes[0].set_ylim(0, 0.74)
    axes[0].set(title="Fixed Causal Test-256", ylabel="Score")
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False, loc="upper left")

    x = np.arange(len(INTENTS))
    qwen_intents = [qwen["per_intent"][intent]["ndcg@10"] for intent in INTENTS]
    sonnet_intents = [sonnet["per_intent"][intent]["ndcg@10"] for intent in INTENTS]
    qwen_bars = axes[1].bar(x - width / 2, qwen_intents, width, color="#176b87", label="Qwen GRPO step 375")
    sonnet_bars = axes[1].bar(x + width / 2, sonnet_intents, width, color="#ef8354", label="Claude Sonnet 4.6")
    axes[1].bar_label(qwen_bars, fmt="%.3f", padding=3, fontsize=8)
    axes[1].bar_label(sonnet_bars, fmt="%.3f", padding=3, fontsize=8)
    axes[1].set_xticks(x, LABELS)
    axes[1].set_ylim(0, 0.56)
    axes[1].set(title="Per-Intent NDCG@10", ylabel="NDCG@10")
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].legend(frameon=False, loc="upper left")

    fig.suptitle("Latest Controlled Result: Qwen GRPO vs. Sonnet")
    output = FIGURES / "mind_group_meeting_latest_test.png"
    fig.savefig(output, dpi=200)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    initial_success()
    latest_comparison()
    print("wrote meeting figures")


if __name__ == "__main__":
    main()
