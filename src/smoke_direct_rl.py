"""Small zero-shot smoke for MIND direct-RL data + parser + reward."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_recall_reward import compute_score, extract_answer_json  # noqa: E402
from sft_common import load_config, ppath  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--backend", default=None, choices=["bm25", "bge", "hybrid"])
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--min_p", type=float, default=0.0)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    args = ap.parse_args()

    cfg = load_config()
    model_name = args.model or cfg.get("grpo", {}).get("base_model", "Qwen/Qwen3-4B-Instruct-2507")
    data_path = ppath(args.data or cfg.get("grpo", {}).get("val_parquet", "data/processed/grpo_direct/val.parquet"))
    if not data_path.exists():
        raise FileNotFoundError(f"{data_path} does not exist; run src/prepare_grpo_data.py first")
    df = pd.read_parquet(data_path).head(args.n)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
    ).eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    outputs = []
    for r in df.itertuples(index=False):
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            prompt = tok.apply_chat_template(
                r.prompt,
                enable_thinking=bool(cfg.get("grpo", {}).get("enable_thinking", False)),
                **kwargs,
            )
        except TypeError:
            prompt = tok.apply_chat_template(r.prompt, **kwargs)
        enc = tok([prompt], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                min_p=args.min_p,
                repetition_penalty=args.repetition_penalty,
                pad_token_id=tok.pad_token_id,
            )
        text = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        gt = r.reward_model["ground_truth"] if isinstance(r.reward_model, dict) else json.loads(r.reward_model)["ground_truth"]
        score = compute_score(
            data_source=r.data_source,
            solution_str=text,
            ground_truth=gt,
            extra_info=r.extra_info,
            retrieval_backend=args.backend or cfg.get("grpo", {}).get("retrieval_backend", "hybrid"),
            topk=int(cfg.get("grpo", {}).get("reward_topk", 5)),
        )
        parsed = extract_answer_json(text)
        outputs.append((text, parsed, score))

    metrics = {}
    for key in [
        "score",
        "retrieval_reward",
        "aggregate_union_recall",
        "parse_success",
        "partial_parse_rate",
        "missing_key_rate",
        "invalid_source_rate",
        "avg_query_length",
        "too_long_rate",
        "duplicate_source_query_rate",
    ]:
        metrics[key] = float(np.mean([s[key] for _, _, s in outputs]))
    print(json.dumps(metrics, indent=2))
    print("\nfirst response:\n" + outputs[0][0])
    if metrics["parse_success"] <= 0:
        raise SystemExit("parse_success is zero")
    if metrics["score"] <= 0:
        raise SystemExit("reward is all zero")


if __name__ == "__main__":
    main()
