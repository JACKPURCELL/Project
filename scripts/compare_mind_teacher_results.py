#!/usr/bin/env python3
"""Compare two MIND teacher-eval CSV files by sample_id."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_csv", required=True)
    ap.add_argument("--candidate_csv", required=True)
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    base = pd.read_csv(args.base_csv)
    cand = pd.read_csv(args.candidate_csv)
    df = base.merge(cand, on="sample_id", suffixes=("_base", "_candidate"))
    diff = df["ndcg@5_candidate"] - df["ndcg@5_base"]
    summary = {
        "n_common": int(len(df)),
        "base_mean_ndcg@5": float(df["ndcg@5_base"].mean()) if len(df) else 0.0,
        "candidate_mean_ndcg@5": float(df["ndcg@5_candidate"].mean()) if len(df) else 0.0,
        "mean_delta_ndcg@5": float(diff.mean()) if len(df) else 0.0,
        "candidate_better_rate": float((diff > 0).mean()) if len(df) else 0.0,
        "candidate_equal_rate": float((diff == 0).mean()) if len(df) else 0.0,
        "candidate_worse_rate": float((diff < 0).mean()) if len(df) else 0.0,
        "base_recall@5": float(df["recall@5_base"].mean()) if len(df) else 0.0,
        "candidate_recall@5": float(df["recall@5_candidate"].mean()) if len(df) else 0.0,
        "base_parse_success": float(df["parse_success_base"].mean()) if len(df) else 0.0,
        "candidate_parse_success": float(df["parse_success_candidate"].mean()) if len(df) else 0.0,
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text + "\n")


if __name__ == "__main__":
    main()

