"""Qwen-embedding full-pool reward for Amazon Beauty sequential GRPO."""
from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

from amazon_qwen_embedding import EmbeddingClient, ProductEmbeddingCache, query_input

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?")
_CACHE: ProductEmbeddingCache | None = None
_CLIENT: EmbeddingClient | None = None


def cache() -> ProductEmbeddingCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = ProductEmbeddingCache()
    return _CACHE


def client() -> EmbeddingClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = EmbeddingClient()
    return _CLIENT


def parse_answer(text: str, min_tokens: int = 100, max_tokens: int = 250) -> dict[str, Any]:
    raw = text or ""
    start = raw.find("<answer>")
    if start < 0:
        return {"valid": False, "partial": False, "query": "", "length": 0,
                "too_short": False, "too_long": False, "format_reward": 0.0}
    start += len("<answer>")
    end = raw.find("</answer>", start)
    partial = end < 0
    body = raw[start:] if partial else raw[start:end]
    try:
        obj = json.loads(body.strip())
    except Exception:  # noqa: BLE001
        return {"valid": False, "partial": partial, "query": "", "length": 0,
                "too_short": False, "too_long": False, "format_reward": 0.0}
    query = obj.get("query") if isinstance(obj, dict) and set(obj) == {"query"} else None
    if not isinstance(query, str) or not query.strip():
        return {"valid": False, "partial": partial, "query": "", "length": 0,
                "too_short": False, "too_long": False, "format_reward": 0.0}
    words = _TOKEN_RE.findall(query)
    too_short = len(words) < min_tokens
    too_long = len(words) > max_tokens
    if too_long:
        query = " ".join(words[:max_tokens])
    format_reward = 1.0
    if partial:
        format_reward *= 0.8
    if too_short:
        format_reward *= max(0.5, len(words) / max(1, min_tokens))
    if too_long:
        format_reward *= 0.5
    return {"valid": True, "partial": partial, "query": query.strip(),
            "length": min(len(words), max_tokens), "too_short": too_short,
            "too_long": too_long, "format_reward": float(format_reward)}


def sigmoid(value: float) -> float:
    value = max(-30.0, min(30.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def zero(parsed: dict[str, Any]) -> dict[str, float]:
    result = {
        "score": 0.0, "retrieval_reward": 0.0, "semantic_reward": 0.0,
        "semantic_positive": 0.0, "semantic_hard_negative": 0.0,
        "semantic_margin": 0.0, "format_reward": float(parsed["format_reward"]),
        "parse_success": float(parsed["valid"]), "partial_parse_rate": float(parsed["partial"]),
        "too_short_rate": float(parsed["too_short"]), "too_long_rate": float(parsed["too_long"]),
        "avg_query_length": float(parsed["length"]), "target_rank": 0.0,
    }
    for k in (10, 50, 200, 1000, 2000):
        result[f"recall@{k}"] = 0.0
    result["ndcg@2000"] = 0.0
    return result


def score_one(
    solution_str: str,
    ground_truth: str | dict,
    *,
    rank_topk: int = 2000,
    min_query_tokens: int = 100,
    max_query_tokens: int = 250,
    semantic_temperature: float = 0.05,
    hard_negative_k: int = 3,
    lambda_semantic: float = 0.1,
    lambda_format: float = 0.02,
) -> dict[str, float]:
    parsed = parse_answer(solution_str, min_query_tokens, max_query_tokens)
    if not parsed["valid"]:
        return zero(parsed)
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    item_cache = cache()
    target_index = item_cache.target_index(str(gt.get("target_item", "")))
    if target_index is None:
        return zero(parsed)

    query_vector = client().embed([query_input(parsed["query"])])[0]
    scores = np.asarray(item_cache.embeddings @ query_vector, dtype=np.float32)
    positive = float(scores[target_index])
    rank = 1 + int(np.count_nonzero(scores > positive))
    retrieval = 1.0 / math.log2(rank + 1) if rank <= rank_topk else 0.0

    scores[target_index] = -np.inf
    negative_k = min(max(1, hard_negative_k), len(scores) - 1)
    hard_negative = float(np.mean(np.partition(scores, -negative_k)[-negative_k:]))
    margin = positive - hard_negative
    semantic = sigmoid(margin / max(1e-6, semantic_temperature))
    total = retrieval + lambda_semantic * semantic + lambda_format * parsed["format_reward"]
    result = {
        "score": float(total), "retrieval_reward": float(retrieval),
        "semantic_reward": float(semantic), "semantic_positive": positive,
        "semantic_hard_negative": hard_negative, "semantic_margin": float(margin),
        "format_reward": float(parsed["format_reward"]), "parse_success": 1.0,
        "partial_parse_rate": float(parsed["partial"]),
        "too_short_rate": float(parsed["too_short"]), "too_long_rate": float(parsed["too_long"]),
        "avg_query_length": float(parsed["length"]), "target_rank": float(rank),
        "ndcg@2000": float(retrieval),
    }
    for k in (10, 50, 200, 1000, 2000):
        result[f"recall@{k}"] = float(rank <= k)
    return result


def compute_score_single(
    data_source: str,
    solution_str: str,
    ground_truth: str | dict,
    extra_info: dict | None = None,
    **kwargs: Any,
) -> dict[str, float]:
    del data_source, extra_info
    return score_one(solution_str, ground_truth, **kwargs)
