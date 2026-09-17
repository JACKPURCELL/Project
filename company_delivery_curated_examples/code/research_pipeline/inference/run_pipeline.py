#!/usr/bin/env python3
"""Generate four intent queries, retrieve their rankings, and fuse the results."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = Path(__file__).resolve().parents[1]
for directory in ("prompts", "retrieval", "reward", "data"):
    sys.path.insert(0, str(PIPELINE / directory))

from fusion import round_robin

INTENTS = {
    "amazon": ("personalized", "complementary", "trending", "brand_loyalty"),
    "mind": ("personalized", "exploratory", "trending", "zeitgeist"),
}


def messages_for(task: str, row: dict, intent: str) -> list[dict]:
    if task == "amazon":
        from amazon_multi_intent_prompt import build_messages

        return build_messages(
            intent=intent,
            purchase_history=row["purchase_history"],
            recent_purchases=row["recent_purchases"],
            trending_context=row["trending_context"],
        )
    from mind_candidate_aware_intent_prompt import build_messages

    return build_messages(
        intent=intent,
        long_term_history=row["long_term_history"],
        current_session=row["current_session"],
        trending_context=row["trending_context"],
        zeitgeist_context=row["zeitgeist_context"],
        candidate_news=row["candidate_news"],
        template_version="v2",
    )


def parse_query(task: str, text: str) -> tuple[str, bool]:
    if task == "amazon":
        from compute_amazon_multi_intent_reward import parse_answer

        parsed = parse_answer(text, 220)
        return parsed["query"], bool(parsed["valid"])
    from compute_mind_candidate_aware_intent_reward import parse_answer

    parsed = parse_answer(text, 220)
    return parsed["query"], bool(parsed["parse_success"])


def load_requests(path: Path, task: str) -> list[dict]:
    rows = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("row_id"), str):
            raise ValueError(f"line {number}: expected a string row_id")
        if row["row_id"] in seen:
            raise ValueError(f"line {number}: duplicate row_id {row['row_id']!r}")
        seen.add(row["row_id"])
        messages_for(task, row, INTENTS[task][0])
        if task == "mind":
            candidates = row.get("candidate_ids")
            if not isinstance(candidates, list) or not candidates or not all(isinstance(x, str) for x in candidates):
                raise ValueError(f"line {number}: expected nonempty candidate_ids")
        rows.append(row)
    if not rows:
        raise ValueError("input contains no requests")
    return rows


def generate(session: requests.Session, args, messages: list[dict]) -> tuple[str, bool]:
    response = session.post(
        args.generation_url.rstrip("/") + "/v1/chat/completions",
        json={
            "model": args.generation_model,
            "messages": messages,
            "temperature": args.temperature,
            "top_p": 1.0,
            "max_tokens": args.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=args.timeout,
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    return choice["message"].get("content") or "", choice.get("finish_reason") == "length"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(INTENTS), required=True)
    parser.add_argument("--input", type=Path, required=True, help="JSONL request contexts")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--generation-url", default="http://127.0.0.1:8000")
    parser.add_argument("--generation-model")
    parser.add_argument("--embedding-url", default="http://127.0.0.1:8001")
    parser.add_argument("--catalog-dir", type=Path)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--dry-run", action="store_true", help="validate input without calling servers")
    args = parser.parse_args()
    if args.topk < 1 or args.max_tokens < 1:
        parser.error("topk and max-tokens must be positive")
    args.generation_model = args.generation_model or f"intentq-{args.task}"
    rows = load_requests(args.input, args.task)
    if args.dry_run:
        print(f"validated {len(rows)} requests, {len(rows) * 4} intent prompts")
        return
    if args.output is None:
        parser.error("--output is required unless --dry-run is used")
    if args.output.resolve().is_relative_to(ROOT / "results" / "inference"):
        parser.error("save new pipeline outputs under runs/ to preserve the packaged examples")

    catalog = args.catalog_dir or ROOT / "artifacts" / "catalog_indexes" / args.task
    if args.task == "amazon":
        from amazon_qwen_embedding import EmbeddingClient, ProductEmbeddingCache, query_input

        cache = ProductEmbeddingCache(catalog)
    else:
        from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input

        cache = NewsEmbeddingCache(catalog)
    client = EmbeddingClient(base_url=args.embedding_url)
    records = []
    with requests.Session() as session:
        for number, row in enumerate(rows, 1):
            if args.task == "mind":
                ids = list(dict.fromkeys(row["candidate_ids"]))
                missing = [item for item in ids if item not in cache.index]
                if missing:
                    raise ValueError(f"{row['row_id']}: catalog has no embeddings for {missing[:5]}")
                indices = np.asarray([cache.index[item] for item in ids], dtype=np.int64)
                embeddings = np.asarray(cache.embeddings[indices], dtype=np.float32)
                ranked_ids = np.asarray(ids)
            else:
                embeddings = cache.embeddings
                ranked_ids = cache.ids

            outputs = []
            for intent in INTENTS[args.task]:
                text, truncated = generate(session, args, messages_for(args.task, row, intent))
                query, valid = parse_query(args.task, text)
                retrieved = []
                if valid:
                    vector = client.embed([query_input(query)])[0]
                    scores = embeddings @ vector
                    order = np.argsort(-scores, kind="stable")[:args.topk]
                    retrieved = ranked_ids[order].astype(str).tolist()
                outputs.append({
                    "intent": intent,
                    "query_text": query,
                    "parsed": valid,
                    "truncated": truncated,
                    "retrieved_ids": retrieved,
                })
            records.append({
                "example_id": f"{args.task}-{number:06d}",
                "source_row_id": row["row_id"],
                "intent_outputs": outputs,
                "fusion_output": {
                    "strategy": "round_robin",
                    "retrieved_ids": round_robin([output["retrieved_ids"] for output in outputs], args.topk),
                },
            })
            print(f"completed {number}/{len(rows)}: {row['row_id']}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "metadata": {
            "task": args.task,
            "artifact_type": "pipeline_run",
            "record_count": len(records),
            "intent_outputs_per_record": 4,
            "fusion_strategy": "round_robin",
        },
        "records": records,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
