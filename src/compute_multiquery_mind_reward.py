"""Fused-list reward for the MultiQuery-RL (no intent labels) ablation on MIND.

The labelled arm scores one query per intent against the impression pool. Here the policy
emits m taxonomy-free queries in a single generation, so there is no label to route on: the
m per-lane rankings of the pool are fused into one ordering and the reward is read off that
fused list. Weights mirror v7 (ndcg 0.6 / auc 0.4 / format 0.01, rank_topk 10) so the two arms
differ only in whether the intents are named.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from amazon_qwen_embedding import query_input
from compute_mind_candidate_aware_intent_reward import (
    auc_reward, first_rank, get_cache, get_client, ndcg, recall,
)
from compute_multiquery_reward import _clip_tokens, parse_queries


def fuse_lists(lists: list[list[int]], total: int) -> list[int]:
    """Per-lane round-robin where each lane advances its own cursor past items already taken.

    Same rule as the `advance` strategy used for the label-free fused evaluation, so training
    and evaluation agree on what a fused list is.
    """
    cursors = [0] * len(lists)
    seen: set[int] = set()
    fused: list[int] = []
    while len(fused) < total:
        progressed = False
        for lane, ids in enumerate(lists):
            while cursors[lane] < len(ids) and ids[cursors[lane]] in seen:
                cursors[lane] += 1
            if cursors[lane] < len(ids):
                item = ids[cursors[lane]]
                cursors[lane] += 1
                seen.add(item)
                fused.append(item)
                progressed = True
        if not progressed:
            break
    return fused


def _empty(parsed: dict[str, Any], m: int) -> dict[str, float]:
    return {"score": 0.0, "retrieval_reward": 0.0, "auc_reward": 0.0,
            "format_reward": float(parsed["format_reward"]), "parse_success": 0.0,
            "coverage": float(parsed["n_queries"]) / float(m), "ndcg@10": 0.0,
            "recall@10": 0.0, "first_rank": 0.0, "candidate_pool_size": 0.0,
            "target_count": 0.0, "n_queries": float(parsed["n_queries"]),
            "avg_query_length": float(parsed["length"])}


def compute_score(data_source: str, solution_str: str, ground_truth: str | dict,
                  extra_info: dict | None = None, *, m: int = 4, rank_topk: int = 10,
                  max_query_tokens: int = 220, ndcg_weight: float = 0.6,
                  auc_weight: float = 0.4, format_weight: float = 0.01,
                  **kwargs: Any) -> dict[str, float]:
    del data_source, extra_info, kwargs
    parsed = parse_queries(solution_str, m, max_query_tokens)
    out = _empty(parsed, m)
    # Short answers are scored on the lanes they did produce; the coverage factor below keeps m
    # lanes strictly better than fewer, so partial credit never rewards emitting fewer queries.
    if parsed["n_queries"] == 0:
        return out

    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    candidate_ids, candidate_embeddings = get_cache().get(
        [str(item) for item in gt.get("candidate_items", [])])
    targets = set(str(item) for item in gt.get("target_items", [])) & set(candidate_ids)
    out["candidate_pool_size"] = float(len(candidate_ids))
    out["target_count"] = float(len(targets))
    if not candidate_ids or not targets:
        return out

    qv = np.asarray(get_client().embed([query_input(_clip_tokens(q)) for q in parsed["queries"]]),
                    dtype=np.float32)
    scores = np.asarray(candidate_embeddings @ qv.T, dtype=np.float32)   # (pool, n_queries)
    lists = [list(np.argsort(-scores[:, j], kind="mergesort")) for j in range(scores.shape[1])]
    fused = fuse_lists(lists, len(candidate_ids))
    ranked = [candidate_ids[i] for i in fused]

    retrieval = ndcg(ranked, targets, int(rank_topk))
    # AUC over the fused ordering: position stands in for a score, so the pairwise comparison is
    # exactly "does the fused list put this positive above this negative".
    pos_score = np.empty(len(candidate_ids), dtype=np.float64)
    pos_score[np.asarray(fused, dtype=int)] = -np.arange(len(fused), dtype=np.float64)
    auc_val = auc_reward(pos_score, candidate_ids, targets) if float(auc_weight) else 0.0

    coverage = float(parsed["n_queries"]) / float(m)
    out.update({
        "score": (float(ndcg_weight) * retrieval + float(auc_weight) * auc_val
                  + float(format_weight) * parsed["format_reward"]) * coverage,
        "retrieval_reward": float(retrieval), "auc_reward": float(auc_val),
        "parse_success": float(parsed["valid"]), "ndcg@10": float(ndcg(ranked, targets, 10)),
        "recall@10": float(recall(ranked, targets, 10)),
        "first_rank": float(first_rank(ranked, targets)),
    })
    return out


def compute_score_single(*args: Any, **kwargs: Any) -> dict[str, float]:
    return compute_score(*args, **kwargs)
