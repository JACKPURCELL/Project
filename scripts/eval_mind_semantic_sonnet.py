#!/usr/bin/env python
"""Evaluate Sonnet on a fixed, stratified MIND semantic-retrieval set."""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from compute_mind_semantic_reward import compute_score  # noqa: E402
from mind_user_description_prompt import apply_user_description_prompt  # noqa: E402

SOURCES = ("personalized", "exploratory", "trending", "zeitgeist")

USER_DESCRIPTION_SYSTEM = """You generate an internal natural-language description of a reader's likely interests for personalized news recommendation.

The description is not shown to the reader. A frozen dense embedding retriever uses it to rank news articles.
Describe the reader, not a list of entities and not instructions for what articles to retrieve. Ground the
description in the supplied history and pre-moment context. Return only a valid JSON object inside <answer> tags."""

USER_DESCRIPTION_REQUIREMENTS = """[USER DESCRIPTION REQUIREMENTS]
- Write 100-250 tokens as one coherent natural-language paragraph.
- Describe this reader's likely interests under the specified intent.
- Express stronger, weaker, stable, adjacent, or current interests naturally when supported by the input.
- For Trending and Zeitgeist, describe which current developments this reader is likely to care about while
  remaining centered on the reader rather than listing all available trends.
- Ground every topic, person, organization, event, location, and preference in the supplied input or a close
  semantic implication.
- Do not use labeled percentage sections, bullet lists, Boolean syntax, keyword or entity lists, candidate IDs,
  explanations, rationales, unsupported specifics, or a fixed content template.

[OUTPUT]
Return exactly:
<answer>
{"query": "your natural-language reader description"}
</answer>

The JSON must contain exactly one key named "query" with a string value."""


def apply_prompt_style(messages: list[dict[str, str]], style: str) -> list[dict[str, str]]:
    if style == "current":
        return messages
    if style != "user_description":
        raise ValueError(f"unknown prompt style: {style}")
    user = next(str(message["content"]) for message in messages if message["role"] == "user")
    match = re.search(r"\[INTENT\]\n([^\n]+)", user)
    if not match:
        raise ValueError("MIND prompt has no intent label")
    intent = match.group(1).strip().lower()
    return apply_user_description_prompt(messages, intent)


def load_or_create_eval_set(data_dir: Path, eval_path: Path, per_source: int, seed: int) -> pd.DataFrame:
    if eval_path.exists():
        sample = pd.read_parquet(eval_path)
    else:
        files = sorted(data_dir.glob("val-*.parquet"))
        if not files:
            raise FileNotFoundError(f"no val shards in {data_dir}")
        val = pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)
        parts = []
        for offset, source in enumerate(SOURCES):
            name = f"mind_semantic_{source}"
            group = val[val.data_source == name]
            if len(group) < per_source:
                raise ValueError(f"{name} has only {len(group)} rows")
            parts.append(group.sample(n=per_source, random_state=seed + offset))
        sample = pd.concat(parts, ignore_index=True)
        sample.insert(0, "eval_id", [f"mind-semantic-{i:04d}" for i in range(len(sample))])
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        sample.to_parquet(eval_path, index=False, engine="pyarrow", row_group_size=len(sample))
    expected = per_source * len(SOURCES)
    if len(sample) != expected or sample.eval_id.nunique() != expected:
        raise ValueError(f"invalid fixed eval set: rows={len(sample)}, expected={expected}")
    return sample


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
            if row.get("raw_output"):
                out[str(row["eval_id"])] = row
        except Exception:  # noqa: BLE001
            continue
    return out


def call_sonnet(client, model: str, messages: list[dict[str, str]], max_tokens: int, retries: int) -> tuple[str, dict]:
    system = "\n\n".join(str(m["content"]) for m in messages if m["role"] == "system")
    conversation = [
        {"role": str(m["role"]), "content": [{"text": str(m["content"])}]}
        for m in messages
        if m["role"] != "system"
    ]
    delay = 2.0
    last_error = None
    for attempt in range(retries):
        try:
            response = client.converse(
                modelId=model,
                system=[{"text": system}],
                messages=conversation,
                inferenceConfig={"maxTokens": int(max_tokens), "temperature": 0.0},
            )
            return response["output"]["message"]["content"][0]["text"], response.get("usage", {})
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            transient = any(x in type(exc).__name__ for x in (
                "Throttl", "TooManyRequests", "ServiceUnavailable", "Timeout", "ModelTimeout"
            ))
            if not transient or attempt + 1 == retries:
                raise
            time.sleep(delay)
            delay = min(30.0, delay * 2)
    raise RuntimeError(f"Bedrock failed: {last_error}")


def generate(sample: pd.DataFrame, args: argparse.Namespace, cache_path: Path) -> list[str]:
    import boto3
    from botocore.config import Config

    cached = load_cache(cache_path)
    client = boto3.client(
        "bedrock-runtime",
        region_name=args.region,
        config=Config(connect_timeout=30, read_timeout=300, retries={"max_attempts": 1}),
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    pending = [row for row in sample.itertuples(index=False) if row.eval_id not in cached]
    print(f"fixed eval rows={len(sample)}, cached={len(cached)}, pending={len(pending)}", flush=True)

    def work(row) -> dict[str, Any]:
        messages = apply_prompt_style(list(row.prompt), args.prompt_style)
        raw, usage = call_sonnet(client, args.model, messages, args.max_tokens, args.retries)
        return {"eval_id": row.eval_id, "model": args.model, "raw_output": raw, "usage": usage}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, row) for row in pending]
        for done, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            cached[result["eval_id"]] = result
            with lock, cache_path.open("a") as handle:
                handle.write(json.dumps(result) + "\n")
            if done % 10 == 0 or done == len(futures):
                print(f"Sonnet generations: {done}/{len(futures)}", flush=True)
    return [cached[str(eval_id)]["raw_output"] for eval_id in sample.eval_id]


def evaluate(
    sample: pd.DataFrame,
    outputs: list[str],
    out_dir: Path,
    prompt_style: str,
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
        "model": "us.anthropic.claude-sonnet-4-6",
        "prompt_style": prompt_style,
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

    lines = [
        "# Sonnet MIND Semantic Retrieval Evaluation",
        "",
        "| Intent | NDCG@10 | Recall@5 | Recall@10 | Parse | Avg query length |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for source in SOURCES:
        row = summary["per_intent"][source]
        lines.append(
            f"| {source.title()} | {row['ndcg@10']:.4f} | {row['recall@5']:.4f} | "
            f"{row['recall@10']:.4f} | {row['parse_success']:.3f} | {row['avg_query_length']:.1f} |"
        )
    overall = summary["overall"]
    lines.append(
        f"| **Macro** | **{overall['ndcg@10']:.4f}** | **{overall['recall@5']:.4f}** | "
        f"**{overall['recall@10']:.4f}** | **{overall['parse_success']:.3f}** | "
        f"**{overall['avg_query_length']:.1f}** |"
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/mind_semantic_grpo_v3")
    parser.add_argument("--eval-path", type=Path, default=ROOT / "data/processed/mind_semantic_eval_256.parquet")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports/mind_semantic_sonnet_256")
    parser.add_argument("--model", default="us.anthropic.claude-sonnet-4-6")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--per-source", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument(
        "--prompt-style",
        choices=["current", "user_description"],
        default="current",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sample = load_or_create_eval_set(args.data_dir, args.eval_path, args.per_source, args.seed)
    outputs = generate(sample, args, args.out_dir / "generations.jsonl")
    evaluate(sample, outputs, args.out_dir, args.prompt_style)


if __name__ == "__main__":
    main()
