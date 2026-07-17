"""Batched dense semantic retrieval reward for source-factorized MIND GRPO."""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any

import numpy as np

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?")
_CACHE: NewsEmbeddingCache | None = None
_CLIENT: EmbeddingClient | None = None


def get_cache() -> NewsEmbeddingCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = NewsEmbeddingCache()
    return _CACHE


def get_client() -> EmbeddingClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = EmbeddingClient()
    return _CLIENT


def parse_answer(text: str, min_tokens: int = 100, max_tokens: int = 250) -> dict[str, Any]:
    raw_text = text or ""
    start = raw_text.find("<answer>")
    if start < 0:
        return {
            "valid": False, "partial": False, "query": "", "length": 0,
            "too_short": False, "too_long": False, "format_reward": 0.0,
        }
    start += len("<answer>")
    end = raw_text.find("</answer>", start)
    partial = end < 0
    body = raw_text[start:] if partial else raw_text[start:end]
    try:
        obj = json.loads(body.strip())
    except Exception:  # noqa: BLE001
        return {
            "valid": False, "partial": partial, "query": "", "length": 0,
            "too_short": False, "too_long": False, "format_reward": 0.0,
        }
    query = obj.get("query") if isinstance(obj, dict) and set(obj) == {"query"} else None
    if not isinstance(query, str) or not query.strip():
        return {
            "valid": False, "partial": partial, "query": "", "length": 0,
            "too_short": False, "too_long": False, "format_reward": 0.0,
        }
    words = _TOKEN_RE.findall(query)
    too_short = len(words) < int(min_tokens)
    too_long = len(words) > int(max_tokens)
    if too_long:
        query = " ".join(words[: int(max_tokens)])
    format_reward = 1.0
    if partial:
        format_reward *= 0.8
    if too_short:
        format_reward *= max(0.5, len(words) / max(1, int(min_tokens)))
    if too_long:
        format_reward *= 0.5
    return {
        "valid": True,
        "partial": partial,
        "query": query.strip(),
        "length": min(len(words), int(max_tokens)),
        "too_short": too_short,
        "too_long": too_long,
        "format_reward": float(format_reward),
    }


def ndcg(ranked: list[str], targets: set[str], topk: int) -> float:
    if not targets:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, nid in enumerate(ranked[: int(topk)], start=1)
        if nid in targets
    )
    ideal = sum(1.0 / math.log2(rank + 1)
                for rank in range(1, min(len(targets), int(topk)) + 1))
    return dcg / ideal if ideal else 0.0


def recall(ranked: list[str], targets: set[str], topk: int) -> float:
    return len(set(ranked[: int(topk)]) & targets) / len(targets) if targets else 0.0


def first_rank(ranked: list[str], targets: set[str]) -> int:
    for rank, nid in enumerate(ranked, start=1):
        if nid in targets:
            return rank
    return 0


def rank_percentile(ranked: list[str], targets: set[str]) -> float:
    """Return mean normalized inverse rank, with rank 1 = 1 and last rank = 0."""
    target_ranks = [rank for rank, nid in enumerate(ranked, start=1) if nid in targets]
    if not target_ranks:
        return 0.0
    if len(ranked) == 1:
        return 1.0
    denominator = max(1, len(ranked) - 1)
    return float(np.mean([(len(ranked) - rank) / denominator for rank in target_ranks]))


def sigmoid(value: float) -> float:
    value = max(-30.0, min(30.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def zero_score(parsed: dict[str, Any], intent: str = "") -> dict[str, float]:
    out = {
        "score": 0.0,
        "retrieval_reward": 0.0,
        "rank_percentile": 0.0,
        "semantic_reward": 0.0,
        "semantic_positive": 0.0,
        "semantic_hard_negative": 0.0,
        "semantic_margin": 0.0,
        "format_reward": float(parsed["format_reward"]),
        "parse_success": float(parsed["valid"]),
        "partial_parse_rate": float(parsed["partial"]),
        "too_short_rate": float(parsed["too_short"]),
        "too_long_rate": float(parsed["too_long"]),
        "avg_query_length": float(parsed["length"]),
        "recall@5": 0.0,
        "recall@10": 0.0,
        "ndcg@10": 0.0,
        "first_relevant_rank": 0.0,
    }
    for source in ("personalized", "exploratory", "trending", "zeitgeist"):
        out[f"ndcg_{source}"] = 0.0
        out[f"recall5_{source}"] = 0.0
        out[f"intent_{source}"] = 1.0 if source == intent else 0.0
    return out


def score_one(
    parsed: dict[str, Any],
    query_embedding: np.ndarray | None,
    ground_truth: str | dict,
    *,
    rank_topk: int,
    semantic_temperature: float,
    hard_negative_k: int,
    lambda_rank_percentile: float,
    lambda_semantic: float,
    lambda_format: float,
) -> dict[str, float]:
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    intent = str(gt.get("intent", ""))
    if not parsed["valid"] or query_embedding is None:
        return zero_score(parsed, intent)

    cache = get_cache()
    block_ndcg, block_recall5, block_recall10, block_rank = [], [], [], []
    block_rank_percentile = []
    positives, negatives, margins = [], [], []
    for block in gt.get("target_blocks", []):
        candidate_ids, candidate_embeddings = cache.get([str(x) for x in block.get("candidate_items", [])])
        targets = set(str(x) for x in block.get("target_items", []))
        if not candidate_ids or not targets:
            continue
        scores = candidate_embeddings @ np.asarray(query_embedding, dtype=np.float32)
        order = np.argsort(-scores, kind="mergesort")
        ranked = [candidate_ids[i] for i in order]
        block_ndcg.append(ndcg(ranked, targets, int(rank_topk)))
        block_recall5.append(recall(ranked, targets, 5))
        block_recall10.append(recall(ranked, targets, 10))
        block_rank.append(first_rank(ranked, targets))
        block_rank_percentile.append(rank_percentile(ranked, targets))

        pos_scores = [float(scores[i]) for i, nid in enumerate(candidate_ids) if nid in targets]
        neg_scores = sorted(
            (float(scores[i]) for i, nid in enumerate(candidate_ids) if nid not in targets),
            reverse=True,
        )[: max(1, int(hard_negative_k))]
        if pos_scores:
            pos = float(np.mean(pos_scores))
            neg = float(np.mean(neg_scores)) if neg_scores else 0.0
            positives.append(pos)
            negatives.append(neg)
            margins.append(pos - neg)

    if not block_ndcg:
        return zero_score(parsed, intent)
    retrieval_reward = float(np.mean(block_ndcg))
    rank_percentile_reward = float(np.mean(block_rank_percentile))
    margin = float(np.mean(margins)) if margins else 0.0
    semantic_reward = sigmoid(margin / max(1e-6, float(semantic_temperature)))
    total = (
        retrieval_reward
        + float(lambda_rank_percentile) * rank_percentile_reward
        + float(lambda_semantic) * semantic_reward
        + float(lambda_format) * float(parsed["format_reward"])
    )
    out = {
        "score": float(total),
        "retrieval_reward": retrieval_reward,
        "rank_percentile": rank_percentile_reward,
        "semantic_reward": float(semantic_reward),
        "semantic_positive": float(np.mean(positives)) if positives else 0.0,
        "semantic_hard_negative": float(np.mean(negatives)) if negatives else 0.0,
        "semantic_margin": margin,
        "format_reward": float(parsed["format_reward"]),
        "parse_success": 1.0,
        "partial_parse_rate": float(parsed["partial"]),
        "too_short_rate": float(parsed["too_short"]),
        "too_long_rate": float(parsed["too_long"]),
        "avg_query_length": float(parsed["length"]),
        "recall@5": float(np.mean(block_recall5)),
        "recall@10": float(np.mean(block_recall10)),
        "ndcg@10": retrieval_reward,
        "first_relevant_rank": float(np.mean(block_rank)),
    }
    for source in ("personalized", "exploratory", "trending", "zeitgeist"):
        out[f"ndcg_{source}"] = retrieval_reward if source == intent else 0.0
        out[f"recall5_{source}"] = float(np.mean(block_recall5)) if source == intent else 0.0
        out[f"intent_{source}"] = 1.0 if source == intent else 0.0
    return out


def compute_score(
    data_sources: list[str],
    solution_strs: list[str],
    ground_truths: list[str | dict],
    extra_infos: list[dict] | None = None,
    rank_topk: int = 10,
    min_query_tokens: int = 100,
    max_query_tokens: int = 250,
    semantic_temperature: float = 0.05,
    hard_negative_k: int = 3,
    lambda_rank_percentile: float = 0.0,
    lambda_semantic: float = 0.1,
    lambda_format: float = 0.02,
    **kwargs,
) -> list[dict[str, float]]:
    del data_sources, extra_infos, kwargs
    parsed = [
        parse_answer(text, min_tokens=int(min_query_tokens), max_tokens=int(max_query_tokens))
        for text in solution_strs
    ]
    valid_indices = [i for i, row in enumerate(parsed) if row["valid"]]
    query_embeddings: dict[int, np.ndarray] = {}
    if valid_indices:
        inputs = [query_input(parsed[i]["query"]) for i in valid_indices]
        vectors = get_client().embed(inputs)
        query_embeddings = {idx: vectors[j] for j, idx in enumerate(valid_indices)}

    return [
        score_one(
            parsed[i],
            query_embeddings.get(i),
            ground_truths[i],
            rank_topk=int(rank_topk),
            semantic_temperature=float(semantic_temperature),
            hard_negative_k=int(hard_negative_k),
            lambda_rank_percentile=float(lambda_rank_percentile),
            lambda_semantic=float(lambda_semantic),
            lambda_format=float(lambda_format),
        )
        for i in range(len(solution_strs))
    ]


def compute_score_single(
    data_source: str,
    solution_str: str,
    ground_truth: str | dict,
    extra_info: dict | None = None,
    **kwargs,
) -> dict[str, float]:
    return compute_score(
        [data_source], [solution_str], [ground_truth], [extra_info or {}], **kwargs
    )[0]
