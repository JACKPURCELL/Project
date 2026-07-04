"""Small base-model zero-shot smoke for Amazon direct-RL data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_amazon_reward import compute_score, extract_answer_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="data/processed/amazon_grpo/val.parquet")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    args = ap.parse_args()

    df = pd.read_parquet(args.data).head(args.n)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    ).eval()

    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        text = tok.apply_chat_template(
            r.prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                repetition_penalty=1.05,
                pad_token_id=tok.eos_token_id,
            )
        gen = tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=False)
        gt = r.reward_model["ground_truth"] if isinstance(r.reward_model, dict) else json.loads(r.reward_model)["ground_truth"]
        parsed = extract_answer_json(gen)
        score = compute_score("amazon_direct_rl", gen, gt)
        rows.append({**score, "parse_success": float(parsed["parse_success"])})
        print(f"\n--- sample {i} ---")
        print(gen[:1600])
        print(json.dumps({k: rows[-1][k] for k in ["score", "retrieval_reward", "aggregate_union_recall", "parse_success"]}, indent=2))

    keys = ["score", "retrieval_reward", "retrieval_ndcg", "aggregate_union_recall", "parse_success", "avg_query_length"]
    mean = {k: sum(float(r.get(k, 0.0)) for r in rows) / len(rows) for k in keys}
    print("\nMEAN")
    print(json.dumps(mean, indent=2))
    if mean["parse_success"] <= 0:
        raise SystemExit("parse success is zero")


if __name__ == "__main__":
    main()
