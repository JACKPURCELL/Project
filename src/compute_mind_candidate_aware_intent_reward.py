"""Per-intent dense reward for current-impression candidate-aware MIND GRPO."""
from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
from rank_utility import aru, parse_anchors


SOURCES = ("personalized", "exploratory", "trending", "zeitgeist")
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
        return {
            "json_parsed": False,
            "parse_success": False,
            "partial": False,
            "query": "",
            "length": 0,
            "too_long": False,
        }
    start += len("<answer>")
    end = raw.find("</answer>", start)
    partial = end < 0
    body = raw[start:] if partial else raw[start:end]
    try:
        obj = json.loads(body.strip())
    except Exception:  # noqa: BLE001
        return {
            "json_parsed": False,
            "parse_success": False,
            "partial": partial,
            "query": "",
            "length": 0,
            "too_long": False,
        }
    if not isinstance(obj, dict):
        return {
            "json_parsed": False,
            "parse_success": False,
            "partial": partial,
            "query": "",
            "length": 0,
            "too_long": False,
        }
    value = obj.get("query")
    valid_string = isinstance(value, str) and bool(value.strip())
    words = _TOKEN_RE.findall(value) if isinstance(value, str) else []
    too_long = len(words) > int(max_tokens)
    query = value.strip() if valid_string else ""
    if too_long:
        query = " ".join(words[: int(max_tokens)])
    exact_keys = set(obj) == {"query"}
    return {
        "json_parsed": True,
        "parse_success": bool(exact_keys and valid_string),
        "partial": partial,
        "query": query,
        "length": min(len(words), int(max_tokens)) if valid_string else 0,
        "too_long": too_long,
        "missing_key_rate": float("query" not in obj),
        "extra_key_rate": len(set(obj) - {"query"}) / max(1, len(obj)),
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


def auc_reward(scores: np.ndarray, candidate_ids: list[str], targets: set[str]) -> float:
    """Impression-level ROC-AUC: fraction of (pos, neg) pairs where pos scores higher
    (ties count 0.5). Dense, un-truncated ranking signal, insensitive to pool size.
    Returns 0.5 (chance) when AUC is undefined (all pos or all neg)."""
    labels = np.array([1 if nid in targets else 0 for nid in candidate_ids])
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
        i = j + 1
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def first_rank(ranked: list[str], targets: set[str]) -> int:
    return next((rank for rank, news_id in enumerate(ranked, start=1) if news_id in targets), 0)


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, value))))


def pairwise_cosine_reward(
    scores: np.ndarray,
    candidate_ids: list[str],
    targets: set[str],
    temperature: float,
    hard_negative_k: int,
) -> tuple[float, float, float]:
    positives = [float(scores[i]) for i, news_id in enumerate(candidate_ids) if news_id in targets]
    negatives = sorted(
        (float(scores[i]) for i, news_id in enumerate(candidate_ids) if news_id not in targets),
        reverse=True,
    )[: max(1, int(hard_negative_k))]
    if not positives:
        return 0.0, 0.0, 0.0
    if not negatives:
        return 1.0, float(np.mean(positives)), 0.0
    values = [
        _sigmoid((positive - negative) / max(1e-6, float(temperature)))
        for positive in positives
        for negative in negatives
    ]
    return float(np.mean(values)), float(np.mean(positives)), float(np.mean(negatives))


def _empty_metrics(parsed: dict[str, Any], intent: str = "") -> dict[str, float]:
    out = {
        "score": 0.0,
        "source_reward": 0.0,
        "retrieval_reward": 0.0,
        "semantic_reward": 0.0,
        "recall@5": 0.0,
        "recall@10": 0.0,
        "first_relevant_rank": 0.0,
        "positive_cosine": 0.0,
        "hard_negative_cosine": 0.0,
        "format_reward": 0.0,
        "parse_success": float(parsed.get("parse_success", False)),
        "json_parse_success": float(parsed.get("json_parsed", False)),
        "partial_parse_rate": float(parsed.get("partial", False)),
        "missing_key_rate": float(parsed.get("missing_key_rate", 1.0)),
        "extra_key_rate": float(parsed.get("extra_key_rate", 0.0)),
        "invalid_source_rate": float(not parsed.get("parse_success", False)),
        "too_long_rate": float(parsed.get("too_long", False)),
        "avg_query_length": float(parsed.get("length", 0)),
        "candidate_pool_size": 0.0,
        "target_count": 0.0,
        "aru": 0.0,
        # Absent here, this key is simply missing on parse-failure rows, and verl's validation
        # aggregation then averages a list containing None -- `TypeError: unsupported operand
        # type(s) for /: 'NoneType' and 'int'`, naming neither the metric nor the step. That killed
        # a 400-step run at step 49. Every key the success path emits has to appear here too.
        "auc_reward": 0.0,
    }
    for source in (*SOURCES, "single"):
        active = float(source == intent)
        out[f"applicable_{source}"] = active
        out[f"ndcg_{source}"] = 0.0
        out[f"recall5_{source}"] = 0.0
        out[f"recall10_{source}"] = 0.0
        out[f"semantic_{source}"] = 0.0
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
    auc_weight: float = 0.0,
    format_weight: float = 0.01,
    utility: str = "",
    anchors: Any = None,
    **kwargs: Any,
) -> dict[str, float]:
    del data_source, extra_info, kwargs
    # `utility="anchored"` swaps the whole `w*NDCG@k + w*AUC` composite for a single Anchored Rank
    # Utility. `rank_topk` then only controls the *reported* NDCG@k metric, never the reward.
    aru_anchors = (parse_anchors(anchors or "mind")
                   if str(utility).lower() == "anchored" else None)
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    intent = str(gt.get("intent", "")).lower()
    parsed = parse_answer(solution_str, max_tokens=int(max_query_tokens))
    out = _empty_metrics(parsed, intent)
    if (intent not in SOURCES and intent != "single") or not parsed["parse_success"]:
        return out

    candidate_ids, candidate_embeddings = get_cache().get([
        str(item) for item in gt.get("candidate_items", [])
    ])
    targets = set(str(item) for item in gt.get("target_items", [])) & set(candidate_ids)
    out["candidate_pool_size"] = float(len(candidate_ids))
    out["target_count"] = float(len(targets))
    if not candidate_ids or not targets:
        return out

    query_embedding = get_client().embed([query_input(parsed["query"])])[0]
    scores = candidate_embeddings @ np.asarray(query_embedding, dtype=np.float32)
    order = np.argsort(-scores, kind="mergesort")
    ranked = [candidate_ids[index] for index in order]

    retrieval = ndcg(ranked, targets, int(rank_topk))
    semantic, positive, negative = pairwise_cosine_reward(
        scores,
        candidate_ids,
        targets,
        temperature=float(semantic_temperature),
        hard_negative_k=int(hard_negative_k),
    )
    auc_val = auc_reward(scores, candidate_ids, targets) if float(auc_weight) else 0.0
    if aru_anchors is not None:
        target_ranks = [i for i, news_id in enumerate(ranked, start=1) if news_id in targets]
        aru_val = aru(target_ranks, len(candidate_ids), aru_anchors)
        source_reward = aru_val
    else:
        aru_val = 0.0
        source_reward = (float(ndcg_weight) * retrieval
                         + float(semantic_weight) * semantic
                         + float(auc_weight) * auc_val)
    format_reward = 0.5 if parsed["too_long"] else 1.0
    if parsed["partial"]:
        format_reward *= 0.8
    format_mix = max(0.0, min(1.0, float(format_weight)))
    score = (1.0 - format_mix) * source_reward + format_mix * format_reward

    recall5 = recall(ranked, targets, 5)
    recall10 = recall(ranked, targets, 10)
    out.update({
        "score": float(score),
        "source_reward": float(source_reward),
        "retrieval_reward": float(retrieval),
        "semantic_reward": float(semantic),
        "auc_reward": float(auc_val),
        # `retrieval_reward` / `ndcg_<intent>` stay true NDCG@rank_topk so tensorboard remains
        # comparable with every earlier run; `aru` is the new reward and is logged separately.
        "aru": float(aru_val),
        "recall@5": float(recall5),
        "recall@10": float(recall10),
        "first_relevant_rank": float(first_rank(ranked, targets)),
        "positive_cosine": float(positive),
        "hard_negative_cosine": float(negative),
        "format_reward": float(format_reward),
        "invalid_source_rate": 0.0,
        f"ndcg_{intent}": float(retrieval),
        f"recall5_{intent}": float(recall5),
        f"recall10_{intent}": float(recall10),
        f"semantic_{intent}": float(semantic),
    })
    return {key: float(value) for key, value in out.items()}


def compute_score_single(
    data_source: str,
    solution_str: str,
    ground_truth: str | dict,
    extra_info: dict | None = None,
    **kwargs: Any,
) -> dict[str, float]:
    return compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs)
