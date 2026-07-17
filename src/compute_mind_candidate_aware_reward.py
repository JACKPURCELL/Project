"""Dense candidate-aware reward for joint four-intent MIND query generation."""
from __future__ import annotations

import json
import math
import re
from itertools import combinations
from typing import Any

import numpy as np

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input

SOURCES = ("Personalized", "Exploratory", "Trending", "Zeitgeist")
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


def parse_answer(text: str, max_tokens: int = 220) -> dict[str, Any]:
    raw = text or ""
    start = raw.find("<answer>")
    if start < 0:
        return {"json_parsed": False, "parse_success": False, "partial": False, "queries": {}}
    start += len("<answer>")
    end = raw.find("</answer>", start)
    partial = end < 0
    body = raw[start:] if partial else raw[start:end]
    try:
        obj = json.loads(body.strip())
    except Exception:  # noqa: BLE001
        return {"json_parsed": False, "parse_success": False, "partial": partial, "queries": {}}
    if not isinstance(obj, dict):
        return {"json_parsed": False, "parse_success": False, "partial": partial, "queries": {}}

    queries = {}
    for source in SOURCES:
        value = obj.get(source)
        valid = isinstance(value, str) and bool(value.strip())
        words = _TOKEN_RE.findall(value) if isinstance(value, str) else []
        too_long = len(words) > int(max_tokens)
        query = value.strip() if valid else ""
        if too_long:
            query = " ".join(words[: int(max_tokens)])
        queries[source] = {
            "query": query,
            "valid": valid,
            "length": min(len(words), int(max_tokens)) if valid else 0,
            "too_long": too_long,
        }
    exact_keys = set(obj) == set(SOURCES)
    all_valid = all(queries[source]["valid"] for source in SOURCES)
    return {
        "json_parsed": True,
        "parse_success": bool(exact_keys and all_valid),
        "partial": partial,
        "queries": queries,
        "missing_key_rate": len(set(SOURCES) - set(obj)) / len(SOURCES),
        "extra_key_rate": len(set(obj) - set(SOURCES)) / max(1, len(obj)),
    }


def ndcg(ranked: list[str], targets: set[str], topk: int) -> float:
    if not targets:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, news_id in enumerate(ranked[: int(topk)], start=1)
        if news_id in targets
    )
    ideal = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, min(len(targets), int(topk)) + 1)
    )
    return dcg / ideal if ideal else 0.0


def recall(ranked: list[str], targets: set[str], topk: int) -> float:
    return len(set(ranked[: int(topk)]) & targets) / len(targets) if targets else 0.0


def first_rank(ranked: list[str], targets: set[str]) -> int:
    return next((rank for rank, news_id in enumerate(ranked, start=1) if news_id in targets), 0)


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, value))))


def pairwise_cosine_reward(
    scores: np.ndarray,
    candidate_ids: list[str],
    targets: set[str],
    temperature: float,
    hard_negative_k: int,
) -> tuple[float, float, float]:
    positive = [float(scores[i]) for i, news_id in enumerate(candidate_ids) if news_id in targets]
    negative = sorted(
        (float(scores[i]) for i, news_id in enumerate(candidate_ids) if news_id not in targets),
        reverse=True,
    )[: max(1, int(hard_negative_k))]
    if not positive:
        return 0.0, 0.0, 0.0
    if not negative:
        return 1.0, float(np.mean(positive)), 0.0
    pairwise = [
        sigmoid((pos - neg) / max(1e-6, float(temperature)))
        for pos in positive for neg in negative
    ]
    return float(np.mean(pairwise)), float(np.mean(positive)), float(np.mean(negative))


def _empty_metrics(parsed: dict[str, Any]) -> dict[str, float]:
    queries = parsed.get("queries", {})
    out = {
        "score": 0.0,
        "source_reward": 0.0,
        "retrieval_reward": 0.0,
        "semantic_reward": 0.0,
        "union_ndcg@10": 0.0,
        "union_recall@5": 0.0,
        "union_recall@10": 0.0,
        "format_reward": 0.0,
        "parse_success": float(parsed.get("parse_success", False)),
        "json_parse_success": float(parsed.get("json_parsed", False)),
        "partial_parse_rate": float(parsed.get("partial", False)),
        "missing_key_rate": float(parsed.get("missing_key_rate", 1.0)),
        "extra_key_rate": float(parsed.get("extra_key_rate", 0.0)),
        "invalid_source_rate": float(np.mean([
            not queries.get(source, {}).get("valid", False) for source in SOURCES
        ])),
        "too_long_rate": float(np.mean([
            queries.get(source, {}).get("too_long", False) for source in SOURCES
        ])),
        "avg_query_length": float(np.mean([
            queries.get(source, {}).get("length", 0) for source in SOURCES
        ])),
        "exact_duplicate_rate": 0.0,
        "near_duplicate_rate": 0.0,
        "active_source_count": 0.0,
    }
    for source in SOURCES:
        key = source.lower()
        out[f"applicable_{key}"] = 0.0
        out[f"ndcg_{key}"] = 0.0
        out[f"recall5_{key}"] = 0.0
        out[f"recall10_{key}"] = 0.0
        out[f"semantic_{key}"] = 0.0
        out[f"rank_{key}"] = 0.0
        out[f"positive_cosine_{key}"] = 0.0
        out[f"hard_negative_cosine_{key}"] = 0.0
    return out


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | dict,
    extra_info: dict | None = None,
    rank_topk: int = 10,
    max_query_tokens: int = 220,
    semantic_temperature: float = 0.05,
    hard_negative_k: int = 5,
    ndcg_weight: float = 0.7,
    semantic_weight: float = 0.3,
    source_weight: float = 0.9,
    union_weight: float = 0.1,
    format_weight: float = 0.01,
    collapse_weight: float = 0.02,
    near_duplicate_threshold: float = 0.95,
    **kwargs,
) -> dict[str, float]:
    del data_source, extra_info, kwargs
    parsed = parse_answer(solution_str, max_tokens=int(max_query_tokens))
    out = _empty_metrics(parsed)
    if not parsed["json_parsed"]:
        return out

    valid_sources = [source for source in SOURCES if parsed["queries"][source]["valid"]]
    embeddings: dict[str, np.ndarray] = {}
    if valid_sources:
        vectors = get_client().embed([
            query_input(parsed["queries"][source]["query"]) for source in valid_sources
        ])
        embeddings = {source: vectors[i] for i, source in enumerate(valid_sources)}

    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    candidate_ids, candidate_embeddings = get_cache().get([
        str(x) for x in gt.get("candidate_items", [])
    ])
    if not candidate_ids:
        return out
    targets_by_intent = {
        source: set(str(x) for x in gt.get("target_items_by_intent", {}).get(source.lower(), []))
        for source in SOURCES
    }
    all_targets = set(str(x) for x in gt.get("all_target_items", []))
    source_rewards = []
    source_ndcgs = []
    source_semantics = []
    score_vectors = []
    for source in SOURCES:
        key = source.lower()
        targets = targets_by_intent[source] & set(candidate_ids)
        applicable = bool(targets)
        out[f"applicable_{key}"] = float(applicable)
        if not applicable:
            continue
        if source not in embeddings:
            source_rewards.append(0.0)
            source_ndcgs.append(0.0)
            source_semantics.append(0.0)
            continue
        scores = candidate_embeddings @ np.asarray(embeddings[source], dtype=np.float32)
        score_vectors.append(scores)
        order = np.argsort(-scores, kind="mergesort")
        ranked = [candidate_ids[i] for i in order]
        source_ndcg = ndcg(ranked, targets, int(rank_topk))
        semantic, positive, negative = pairwise_cosine_reward(
            scores,
            candidate_ids,
            targets,
            temperature=float(semantic_temperature),
            hard_negative_k=int(hard_negative_k),
        )
        source_reward = float(ndcg_weight) * source_ndcg + float(semantic_weight) * semantic
        source_rewards.append(source_reward)
        source_ndcgs.append(source_ndcg)
        source_semantics.append(semantic)
        out[f"ndcg_{key}"] = source_ndcg
        out[f"recall5_{key}"] = recall(ranked, targets, 5)
        out[f"recall10_{key}"] = recall(ranked, targets, 10)
        out[f"semantic_{key}"] = semantic
        out[f"rank_{key}"] = float(first_rank(ranked, targets))
        out[f"positive_cosine_{key}"] = positive
        out[f"hard_negative_cosine_{key}"] = negative

    valid_vectors = [(source, embeddings[source]) for source in valid_sources]
    pair_similarities = [
        float(np.dot(left_vector, right_vector))
        for (_, left_vector), (_, right_vector) in combinations(valid_vectors, 2)
    ]
    normalized_queries = [
        " ".join(parsed["queries"][source]["query"].lower().split()) for source in valid_sources
    ]
    exact_pairs = [left == right for left, right in combinations(normalized_queries, 2)]
    exact_duplicate_rate = float(np.mean(exact_pairs)) if exact_pairs else 0.0
    near_duplicate_rate = float(np.mean([
        max(0.0, (similarity - float(near_duplicate_threshold)) /
            max(1e-6, 1.0 - float(near_duplicate_threshold)))
        for similarity in pair_similarities
    ])) if pair_similarities else 0.0
    collapse = max(exact_duplicate_rate, near_duplicate_rate)

    union_ndcg = union_recall5 = union_recall10 = 0.0
    if embeddings and all_targets:
        all_score_vectors = [
            candidate_embeddings @ np.asarray(embeddings[source], dtype=np.float32)
            for source in valid_sources
        ]
        fused_scores = np.max(np.stack(all_score_vectors, axis=0), axis=0)
        fused_order = np.argsort(-fused_scores, kind="mergesort")
        fused_ranked = [candidate_ids[i] for i in fused_order]
        union_targets = all_targets & set(candidate_ids)
        union_ndcg = ndcg(fused_ranked, union_targets, int(rank_topk))
        union_recall5 = recall(fused_ranked, union_targets, 5)
        union_recall10 = recall(fused_ranked, union_targets, 10)

    format_reward = float(np.mean([
        (1.0 if parsed["queries"][source]["valid"] else 0.0)
        * (0.5 if parsed["queries"][source]["too_long"] else 1.0)
        for source in SOURCES
    ]))
    if parsed["partial"]:
        format_reward *= 0.8
    if not parsed["parse_success"]:
        format_reward *= 0.5
    mean_source_reward = float(np.mean(source_rewards)) if source_rewards else 0.0
    total = (
        float(source_weight) * mean_source_reward
        + float(union_weight) * union_ndcg
        + float(format_weight) * format_reward
        - float(collapse_weight) * collapse
    )
    out.update({
        "score": float(total),
        "source_reward": mean_source_reward,
        "retrieval_reward": float(np.mean(source_ndcgs)) if source_ndcgs else 0.0,
        "semantic_reward": float(np.mean(source_semantics)) if source_semantics else 0.0,
        "union_ndcg@10": union_ndcg,
        "union_recall@5": union_recall5,
        "union_recall@10": union_recall10,
        "format_reward": format_reward,
        "exact_duplicate_rate": exact_duplicate_rate,
        "near_duplicate_rate": near_duplicate_rate,
        "active_source_count": float(len(source_rewards)),
    })
    return {key: float(value) for key, value in out.items()}


def compute_score_single(
    data_source: str,
    solution_str: str,
    ground_truth: str | dict,
    extra_info: dict | None = None,
    **kwargs,
) -> dict[str, float]:
    return compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs)
