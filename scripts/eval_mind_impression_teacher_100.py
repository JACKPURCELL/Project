#!/usr/bin/env python3
"""Evaluate large-model query generation on 100 MIND impression retrieval samples.

This is a teacher sanity-check for on-policy distillation:
same history-only input -> model query -> frozen BM25 over hidden impression pool.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from compute_mind_impression_reward import compute_score, extract_answer_json  # noqa: E402
from sft_common import load_config, ppath  # noqa: E402


REWRITE_SYSTEM = (
    "You improve internal retrieval queries for personalized news recommendation.\n\n"
    "The query is used by a frozen BM25 retriever. It is not shown to the user. "
    "The final response must be only a valid JSON object inside <answer> tags."
)

REWRITE_USER_TEMPLATE = """Given the original task input and a previous student query, rewrite the query to improve retrieval.

You cannot see candidate news ids, candidate titles, or the clicked target. Use only the user's recent clicked news history and the feedback score.

[ORIGINAL TASK]
{original_user_prompt}

[STUDENT QUERY]
{student_query}

[STUDENT RETRIEVAL FEEDBACK]
NDCG@5: {student_ndcg5}
Recall@5: {student_recall5}
First relevant rank, 0 if missed: {student_rank}

[OUTPUT REQUIREMENTS]
Return exactly one JSON object inside <answer> tags.
The JSON must contain exactly one key: "query".
The value must be a single compact BM25 retrieval query string.
Do not include explanations, scores, rationales, nested objects, candidate ids, or extra keys.

Example output format:
<answer>
{{ "query": "(\\"sports\\" OR \\"NBA\\" OR \\"Los Angeles Lakers\\") AND (\\"playoffs\\" OR \\"trade rumors\\" OR \\"injury report\\")" }}
</answer>"""

STRICT_JSON_REMINDER = """

[STRICT JSON REMINDER]
The value of "query" must be a JSON string.
Valid: { "query": "(sports OR NBA OR Lakers) AND (playoffs OR injury report)" }
Invalid: { "query": ("sports" OR "NBA") AND ("playoffs") }
Start the final response with <answer> and put only valid JSON inside it."""


def apply_chat_template(tokenizer: Any, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_or_create_sample(args: argparse.Namespace) -> pd.DataFrame:
    sample_path = Path(args.sample_path) if args.sample_path else None
    if sample_path and sample_path.exists():
        df = pd.read_json(sample_path, lines=True)
        return df.head(int(args.sample_size)).copy()

    df = pd.read_parquet(args.data)
    if args.max_prompt_chars > 0:
        df = df[df["prompt"].map(lambda p: len(p[1]["content"]) <= args.max_prompt_chars)].copy()
    sample = df.sample(n=min(args.sample_size, len(df)), random_state=args.seed).reset_index(drop=True)
    rows = []
    for i, row in sample.iterrows():
        gt = json.loads(row.reward_model["ground_truth"])
        rows.append({
            "sample_id": int(i),
            "data_source": row.data_source,
            "prompt": row.prompt,
            "reward_model": row.reward_model,
            "extra_info": row.extra_info,
            "user_id": gt.get("user_id", ""),
            "impression_id": gt.get("impression_id", 0),
            "n_candidates": len(gt.get("candidate_items", [])),
            "n_targets": len(gt.get("target_items", [])),
        })
    out = pd.DataFrame(rows)
    if sample_path:
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_json(sample_path, orient="records", lines=True)
    return out


def read_student_csv(path: str) -> dict[int, dict[str, str]]:
    rows: dict[int, dict[str, str]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows[int(row["sample_id"])] = row
    return rows


def build_generation_messages(row: pd.Series, mode: str, student_rows: dict[int, dict[str, str]] | None) -> list[dict[str, str]]:
    if mode == "zero_shot":
        return row.prompt
    if not student_rows:
        raise ValueError("--student_csv is required for rewrite mode")
    student = student_rows[int(row.sample_id)]
    original_user_prompt = row.prompt[1]["content"]
    user = REWRITE_USER_TEMPLATE.format(
        original_user_prompt=original_user_prompt,
        student_query=student.get("query", ""),
        student_ndcg5=student.get("ndcg@5", student.get("retrieval_reward", "")),
        student_recall5=student.get("recall@5", ""),
        student_rank=student.get("rank", ""),
    )
    return [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": user}]


def maybe_add_strict_json(messages: list[dict[str, str]], enabled: bool) -> list[dict[str, str]]:
    if not enabled:
        return messages
    out = [dict(m) for m in messages]
    for i in range(len(out) - 1, -1, -1):
        if out[i].get("role") == "user":
            out[i]["content"] = out[i].get("content", "") + STRICT_JSON_REMINDER
            break
    return out


def generate(args: argparse.Namespace, sample: pd.DataFrame) -> list[str]:
    if args.provider == "bedrock":
        return generate_bedrock(args, sample)
    return generate_vllm(args, sample)


def generate_vllm(args: argparse.Namespace, sample: pd.DataFrame) -> list[str]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    student_rows = read_student_csv(args.student_csv) if args.student_csv else None
    prompts = [
        apply_chat_template(
            tokenizer,
            maybe_add_strict_json(build_generation_messages(row, args.mode, student_rows), args.strict_json_prompt),
            enable_thinking=args.enable_thinking,
        )
        for row in sample.itertuples(index=False)
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        trust_remote_code=args.trust_remote_code,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
    )
    try:
        sampling = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            max_tokens=args.max_tokens,
            repetition_penalty=args.repetition_penalty,
        )
    except TypeError:
        sampling = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            repetition_penalty=args.repetition_penalty,
        )
    outputs = llm.generate(prompts, sampling)
    return [o.outputs[0].text for o in outputs]


def call_bedrock_once(client: Any, model_id: str, messages: list[dict[str, str]], args: argparse.Namespace) -> str:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    user_messages = [
        {"role": m["role"], "content": [{"text": m["content"]}]}
        for m in messages
        if m["role"] != "system"
    ]
    delay = 2.0
    last_err: Exception | None = None
    for _ in range(args.max_retries):
        try:
            inference_config = {
                "maxTokens": int(args.max_tokens),
                "temperature": float(args.temperature),
            }
            if args.bedrock_use_top_p:
                inference_config.pop("temperature", None)
                inference_config["topP"] = float(args.top_p)
            response = client.converse(
                modelId=model_id,
                system=[{"text": system}] if system else [],
                messages=user_messages,
                inferenceConfig=inference_config,
            )
            return response["output"]["message"]["content"][0]["text"]
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            name = type(exc).__name__
            if (
                "Throttl" in name
                or "TooManyRequests" in name
                or "ServiceUnavailable" in name
                or "Timeout" in name
                or "ModelTimeout" in name
            ):
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
                continue
            raise
    raise RuntimeError(f"Bedrock failed after {args.max_retries} retries: {last_err}")


def generate_bedrock(args: argparse.Namespace, sample: pd.DataFrame) -> list[str]:
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "bedrock-runtime",
        region_name=args.bedrock_region,
        config=Config(
            connect_timeout=int(args.connect_timeout),
            read_timeout=int(args.read_timeout),
            retries={"max_attempts": 1},
        ),
    )
    student_rows = read_student_csv(args.student_csv) if args.student_csv else None
    prompts = [
        maybe_add_strict_json(build_generation_messages(row, args.mode, student_rows), args.strict_json_prompt)
        for row in sample.itertuples(index=False)
    ]
    outputs = [""] * len(prompts)

    def work(i: int, messages: list[dict[str, str]]) -> tuple[int, str]:
        text = call_bedrock_once(client, args.model, messages, args)
        return i, text

    with ThreadPoolExecutor(max_workers=int(args.workers)) as executor:
        futures = [executor.submit(work, i, messages) for i, messages in enumerate(prompts)]
        for done, fut in enumerate(as_completed(futures), start=1):
            i, text = fut.result()
            outputs[i] = text
            if done % 10 == 0 or done == len(futures):
                print(f"bedrock generations: {done}/{len(futures)}", flush=True)
    return outputs


def evaluate_rows(sample: pd.DataFrame, raw_outputs: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    cfg = load_config()
    news = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"]))
    title_of = dict(zip(news.news_id.astype(str), news.title.astype(str)))
    out = []
    for row, raw in zip(sample.itertuples(index=False), raw_outputs):
        parsed = extract_answer_json(raw, token_cap=args.query_token_cap)
        reward = compute_score(
            "mind_impression_rl",
            raw,
            row.reward_model["ground_truth"],
            topk=args.reward_topk,
            lambda_format=0.0,
            lambda_component=0.0,
            query_token_cap=args.query_token_cap,
        )
        gt = json.loads(row.reward_model["ground_truth"])
        targets = [str(x) for x in gt.get("target_items", [])]
        target_titles = [title_of.get(t, "") for t in targets]
        out.append({
            "sample_id": int(row.sample_id),
            "model": args.model,
            "mode": args.mode,
            "user_id": row.user_id,
            "impression_id": int(row.impression_id),
            "n_candidates": int(row.n_candidates),
            "n_targets": int(row.n_targets),
            "target_items": " ".join(targets),
            "target_titles": " || ".join(target_titles),
            "raw_output": raw,
            "query": parsed["query"],
            "parse_success": reward["parse_success"],
            "partial_parse_rate": reward["partial_parse_rate"],
            "invalid_query_rate": reward["invalid_query_rate"],
            "avg_query_length": reward["avg_query_length"],
            "too_long_rate": reward["too_long_rate"],
            "rank": reward["rank"],
            "retrieval_reward": reward["retrieval_reward"],
            "recall@1": reward["recall@1"],
            "recall@5": reward["recall@5"],
            "recall@10": reward["recall@10"],
            "ndcg@1": reward["ndcg@1"],
            "ndcg@5": reward["ndcg@5"],
            "ndcg@10": reward["ndcg@10"],
        })
    return out


def write_summary(rows: list[dict[str, Any]], out_path: Path) -> dict[str, float]:
    numeric = [
        "parse_success",
        "retrieval_reward",
        "recall@1",
        "recall@5",
        "recall@10",
        "ndcg@1",
        "ndcg@5",
        "ndcg@10",
        "avg_query_length",
    ]
    summary = {"n": float(len(rows))}
    for key in numeric:
        vals = [float(r[key]) for r in rows]
        summary[f"mean_{key}"] = float(np.mean(vals)) if vals else 0.0
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/mind_impression_grpo_history/val.parquet")
    ap.add_argument("--sample_path", default="reports/mind_impression_teacher_100/sample_100.jsonl")
    ap.add_argument("--out_csv", default="reports/mind_impression_teacher_100/results.csv")
    ap.add_argument("--summary_json", default="reports/mind_impression_teacher_100/summary.json")
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--provider", choices=["vllm", "bedrock"], default="vllm")
    ap.add_argument("--bedrock_region", default="us-east-1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_retries", type=int, default=6)
    ap.add_argument("--connect_timeout", type=int, default=10)
    ap.add_argument("--read_timeout", type=int, default=60)
    ap.add_argument("--bedrock_use_top_p", action="store_true")
    ap.add_argument("--mode", choices=["zero_shot", "rewrite"], default="zero_shot")
    ap.add_argument("--student_csv", default="")
    ap.add_argument("--sample_size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_prompt_chars", type=int, default=0)
    ap.add_argument("--tensor_parallel_size", type=int, default=4)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--min_p", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    ap.add_argument("--reward_topk", type=int, default=5)
    ap.add_argument("--query_token_cap", type=int, default=80)
    ap.add_argument("--enable_thinking", action="store_true")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--prepare_only", action="store_true")
    ap.add_argument("--strict_json_prompt", action="store_true")
    args = ap.parse_args()

    sample = load_or_create_sample(args)
    if args.prepare_only:
        print(f"prepared {len(sample)} samples -> {args.sample_path}")
        return
    raw_outputs = generate(args, sample)
    rows = evaluate_rows(sample, raw_outputs, args)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = write_summary(rows, Path(args.summary_json))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
