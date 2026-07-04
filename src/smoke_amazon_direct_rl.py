"""Smoke test Amazon GRPO data + parser + reward without loading a policy model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_amazon_reward import compute_score, extract_answer_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/amazon_grpo/val.parquet")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    df = pd.read_parquet(args.data).head(args.n)
    if df.empty:
        raise SystemExit(f"no rows in {args.data}")

    scores = []
    for r in df.itertuples(index=False):
        gt = r.reward_model["ground_truth"] if isinstance(r.reward_model, dict) else json.loads(r.reward_model)["ground_truth"]
        g = json.loads(gt)
        target = g["target_item"]
        row_q = f"{target} OR beauty product"
        sol = "<answer>\n" + json.dumps({
            "Personalized": row_q,
            "Exploratory": row_q,
            "Trending": row_q,
        }, indent=2) + "\n</answer>"
        parsed = extract_answer_json(sol)
        score = compute_score("amazon_direct_rl", sol, gt)
        scores.append(score)
        if not parsed["parse_success"]:
            raise SystemExit("parser failed on smoke solution")

    mean = {
        k: sum(float(s.get(k, 0.0)) for s in scores) / len(scores)
        for k in ["score", "retrieval_reward", "retrieval_ndcg", "aggregate_union_recall", "format_reward"]
    }
    print(json.dumps(mean, indent=2))
    if mean["format_reward"] <= 0:
        raise SystemExit("format reward is zero")
    if mean["retrieval_reward"] <= 0:
        raise SystemExit("retrieval reward is all zero")


if __name__ == "__main__":
    main()
