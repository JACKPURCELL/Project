#!/usr/bin/env python
"""Evaluate a local Qwen checkpoint on the fixed Sonnet MIND semantic set."""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd
from transformers import AutoProcessor, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from compute_mind_semantic_reward import compute_score  # noqa: E402
from mind_intent_retrieval_prompt import apply_intent_retrieval_prompt  # noqa: E402
from mind_user_description_prompt import apply_user_description_prompt  # noqa: E402

SOURCES = ("personalized", "exploratory", "trending", "zeitgeist")


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cached = {}
    if not path.exists():
        return cached
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
            if row.get("raw_output"):
                cached[str(row["eval_id"])] = row
        except Exception:  # noqa: BLE001
            continue
    return cached


def completion(
    endpoint: str, model: str, prompt: str, max_tokens: int, args: argparse.Namespace
) -> str:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": args.temperature if args.do_sample else 0.0,
        "top_p": args.top_p if args.do_sample else 1.0,
        "top_k": args.top_k if args.do_sample else -1,
        "min_p": args.min_p if args.do_sample else 0.0,
        "repetition_penalty": args.repetition_penalty,
        "seed": args.seed,
    }).encode()
    request = Request(
        endpoint.rstrip("/") + "/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=300) as response:  # noqa: S310
        return json.load(response)["choices"][0]["text"]


def generate(sample: pd.DataFrame, args: argparse.Namespace, cache_path: Path) -> list[str]:
    try:
        template_handler = AutoProcessor.from_pretrained(args.model_path)
    except Exception:  # noqa: BLE001
        template_handler = AutoTokenizer.from_pretrained(args.model_path)
    cached = load_cache(cache_path)
    lock = threading.Lock()
    pending = [row for row in sample.itertuples(index=False) if row.eval_id not in cached]
    print(f"fixed eval rows={len(sample)}, cached={len(cached)}, pending={len(pending)}", flush=True)

    def work(row) -> dict[str, str]:
        messages = list(row.prompt)
        if args.prompt_style == "user_description":
            messages = apply_user_description_prompt(messages, row.extra_info["intent"])
        elif args.prompt_style == "intent_retrieval":
            messages = apply_intent_retrieval_prompt(messages, row.extra_info["intent"])
        prompt = template_handler.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        raw = completion(
            args.endpoint, args.served_model_name, prompt, args.max_tokens, args
        )
        return {"eval_id": str(row.eval_id), "raw_output": raw}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, row) for row in pending]
        for done, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            cached[result["eval_id"]] = result
            with lock, cache_path.open("a") as handle:
                handle.write(json.dumps(result) + "\n")
            if done % 16 == 0 or done == len(futures):
                print(f"Qwen generations: {done}/{len(futures)}", flush=True)
    return [cached[str(eval_id)]["raw_output"] for eval_id in sample.eval_id]


def generate_transformers(
    sample: pd.DataFrame, args: argparse.Namespace, cache_path: Path
) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM

    try:
        template_handler = AutoProcessor.from_pretrained(args.model_path)
    except Exception:  # noqa: BLE001
        template_handler = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer = getattr(template_handler, "tokenizer", template_handler)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map={"": args.device},
    ).eval()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    cached = load_cache(cache_path)
    pending = [row for row in sample.itertuples(index=False) if row.eval_id not in cached]
    print(f"fixed eval rows={len(sample)}, cached={len(cached)}, pending={len(pending)}", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(pending), args.batch_size):
        rows = pending[start:start + args.batch_size]
        prompts = [
            template_handler.apply_chat_template(
                (
                    apply_user_description_prompt(list(row.prompt), row.extra_info["intent"])
                    if args.prompt_style == "user_description"
                    else apply_intent_retrieval_prompt(list(row.prompt), row.extra_info["intent"])
                    if args.prompt_style == "intent_retrieval"
                    else list(row.prompt)
                ),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for row in rows
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(args.device)
        input_length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            generation_kwargs = {
                "max_new_tokens": args.max_tokens,
                "do_sample": args.do_sample,
                "repetition_penalty": args.repetition_penalty,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if args.do_sample:
                generation_kwargs.update({
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "min_p": args.min_p,
                })
            generated = model.generate(
                **inputs,
                **generation_kwargs,
            )
        outputs = tokenizer.batch_decode(
            generated[:, input_length:], skip_special_tokens=False
        )
        with cache_path.open("a") as handle:
            for row, raw in zip(rows, outputs, strict=True):
                result = {"eval_id": str(row.eval_id), "raw_output": raw}
                cached[result["eval_id"]] = result
                handle.write(json.dumps(result) + "\n")
        done = min(start + len(rows), len(pending))
        print(f"Transformers generations: {done}/{len(pending)}", flush=True)
    return [cached[str(eval_id)]["raw_output"] for eval_id in sample.eval_id]


def evaluate(
    sample: pd.DataFrame,
    outputs: list[str],
    out_dir: Path,
    model: str,
    prompt_style: str,
    args: argparse.Namespace,
) -> None:
    scores = compute_score(
        data_sources=sample.data_source.tolist(),
        solution_strs=outputs,
        ground_truths=[row["ground_truth"] for row in sample.reward_model],
        extra_infos=sample.extra_info.tolist(),
    )
    records = []
    for row, raw, score in zip(sample.itertuples(index=False), outputs, scores, strict=True):
        records.append({
            "eval_id": row.eval_id,
            "data_source": row.data_source,
            "intent": row.extra_info["intent"],
            "raw_output": raw,
            **score,
        })
    frame = pd.DataFrame(records)
    frame.to_csv(out_dir / "results.csv", index=False)
    metrics = [
        "score", "retrieval_reward", "ndcg@10", "recall@5", "recall@10",
        "semantic_reward", "semantic_margin", "format_reward", "parse_success",
        "too_short_rate", "too_long_rate", "avg_query_length",
    ]
    summary: dict[str, Any] = {
        "model": model,
        "prompt_style": prompt_style,
        "decoding": {
            "do_sample": args.do_sample,
            "temperature": args.temperature if args.do_sample else 0.0,
            "top_p": args.top_p if args.do_sample else 1.0,
            "top_k": args.top_k if args.do_sample else -1,
            "min_p": args.min_p if args.do_sample else 0.0,
            "repetition_penalty": args.repetition_penalty,
            "seed": args.seed,
        },
        "rows": len(frame),
        "overall": {key: float(frame[key].mean()) for key in metrics},
        "per_intent": {},
    }
    for source in SOURCES:
        group = frame[frame.intent == source]
        summary["per_intent"][source] = {
            "rows": len(group),
            **{key: float(group[key].mean()) for key in metrics},
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-path", type=Path, default=ROOT / "data/processed/mind_semantic_eval_256.parquet")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--served-model-name", default="qwen-grpo")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8002")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--backend", choices=("endpoint", "transformers"), default="endpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument(
        "--prompt-style",
        choices=("current", "user_description", "intent_retrieval"),
        default="current",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sample = pd.read_parquet(args.eval_path)
    if args.backend == "transformers":
        outputs = generate_transformers(sample, args, args.out_dir / "generations.jsonl")
    else:
        outputs = generate(sample, args, args.out_dir / "generations.jsonl")
    evaluate(sample, outputs, args.out_dir, args.model_path, args.prompt_style, args)


if __name__ == "__main__":
    main()
