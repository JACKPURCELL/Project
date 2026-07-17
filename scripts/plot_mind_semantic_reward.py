#!/usr/bin/env python3
"""Plot MIND semantic GRPO train reward and deterministic validation NDCG."""
from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt  # noqa: E402

SOURCES = ("personalized", "exploratory", "trending", "zeitgeist")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"


def metric(line: str, name: str) -> float | None:
    match = re.search(re.escape(name) + r":(?:np\.float64\()?" + NUMBER, line)
    return float(match.group(1)) if match else None


def parse_logs(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    train_by_step: dict[int, dict] = {}
    validations_by_step: dict[int, dict] = {}
    for path in paths:
        for raw in path.open(errors="replace"):
            line = ANSI_RE.sub("", raw)
            step_match = re.search(r"step:(\d+)\s+-", line)
            if not step_match:
                continue
            step = int(step_match.group(1))
            reward = metric(line, "critic/score/mean")
            if reward is not None:
                train_by_step[step] = {
                    "step": step,
                    "reward": reward,
                    "reward_min": metric(line, "critic/score/min"),
                    "reward_max": metric(line, "critic/score/max"),
                    "kl_loss": metric(line, "actor/kl_loss"),
                    "pg_loss": metric(line, "actor/pg_loss"),
                }
            values = {
                source: metric(line, f"val-aux/mind_semantic_{source}/ndcg@10/mean@1")
                for source in SOURCES
            }
            if all(value is not None for value in values.values()):
                row = {"step": step, **values}
                row["macro_ndcg"] = sum(values.values()) / len(values)
                validations_by_step[step] = row
    return (
        [train_by_step[k] for k in sorted(train_by_step)],
        [validations_by_step[k] for k in sorted(validations_by_step)],
    )


def rolling(values: list[float], window: int) -> list[float]:
    out = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out.append(sum(values[start:i + 1]) / (i - start + 1))
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(train: list[dict], val: list[dict], output: Path, resume_step: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)

    xs = [row["step"] for row in train]
    rewards = [row["reward"] for row in train]
    axes[0].plot(xs, rewards, color="#7f8c8d", alpha=0.28, linewidth=0.8, label="Batch reward")
    axes[0].plot(xs, rolling(rewards, 20), color="#176b87", linewidth=2.1, label="20-step mean")
    axes[0].axvline(resume_step, color="#b23a48", linestyle="--", linewidth=1, label="Resume boundary")
    axes[0].set(title="Training Reward", xlabel="GRPO step", ylabel="Total reward")
    axes[0].grid(alpha=0.22)
    axes[0].legend(frameon=False)

    colors = {
        "personalized": "#176b87",
        "exploratory": "#7a5195",
        "trending": "#ef8354",
        "zeitgeist": "#2a9d8f",
    }
    before = [row for row in val if row["step"] < resume_step]
    after = [row for row in val if row["step"] >= resume_step]
    for source in SOURCES:
        if before:
            axes[1].plot(
                [row["step"] for row in before], [row[source] for row in before],
                marker="o", markersize=3, linewidth=1.5, color=colors[source], label=source.title(),
            )
        if after:
            axes[1].plot(
                [row["step"] for row in after], [row[source] for row in after],
                marker="s", markersize=3, linewidth=1.2, linestyle="--", color=colors[source],
            )
    axes[1].axvline(resume_step, color="#b23a48", linestyle="--", linewidth=1)
    axes[1].set(title="Validation NDCG@10", xlabel="GRPO step", ylabel="NDCG@10")
    axes[1].grid(alpha=0.22)
    axes[1].legend(frameon=False, ncol=2)
    axes[1].text(
        0.99, 0.02, "Dashed segment uses the post-resume val sample",
        transform=axes[1].transAxes, ha="right", va="bottom", fontsize=8, color="#555555",
    )

    fig.suptitle("MIND Semantic Multi-Intent GRPO")
    fig.savefig(output, dpi=190)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-step", type=int, default=325)
    args = parser.parse_args()
    train, val = parse_logs(args.log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stem = args.output.with_suffix("")
    write_csv(stem.with_name(stem.name + "_train.csv"), train)
    write_csv(stem.with_name(stem.name + "_val.csv"), val)
    plot(train, val, args.output, args.resume_step)
    print(f"train={len(train)} val={len(val)} output={args.output}")


if __name__ == "__main__":
    main()
