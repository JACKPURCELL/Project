"""Multi-intent full-catalog retrieval reward for ESCI (Amazon Shopping Queries) GRPO.

One generated natural-language description per intent is embedded and ranked against the ENTIRE
205k-product ESCI catalog. For intent i, the positives are exactly the products a human annotator
labelled with relation i for that query (Exact / Substitute / Complement). Products the annotators
gave to the OTHER intents of the same query are not positives, so they sit in the pool as hard
negatives: a Complement description that drifts into describing the exact match gets ranked well on
items that earn no credit. That is what keeps the three intents from collapsing into one.

Reward (same shape as MIND v7 / Amazon Beauty):
  ndcg_weight * NDCG@k + auc_weight * global-rank + format_weight * format
    NDCG@k    — binary relevance over intent-i positives, truncated at k (0 outside the cutoff)
    global-rank — mean over positives of 1 - (rank-1)/(N-1): the fraction of the catalog each
                  positive beats. Dense everywhere, so it still gives gradient when every positive
                  lies outside the top-k (the large-catalog cold-start regime).
Defaults: 0.6 / 0.4 / 0.02.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

from esci_qwen_embedding import CatalogEmbeddings, EmbeddingClient, query_input
from rank_utility import aru, parse_anchors

_CACHE = None
_CLIENT = None

INTENTS = ("exact", "substitute", "complement", "single")
RECALL_KS = (10, 50, 100, 500, 2000)


def cache() -> CatalogEmbeddings:
    global _CACHE
    if _CACHE is None:
        _CACHE = CatalogEmbeddings()
    return _CACHE


def client() -> EmbeddingClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = EmbeddingClient()
    return _CLIENT


def parse_answer(text: str, max_tokens: int = 220) -> dict[str, Any]:
    raw = text or ""
    start = raw.find("<answer>")
    ok = start >= 0
    query = ""
    if ok:
        start += len("<answer>")
        end = raw.find("</answer>", start)
        body = raw[start:] if end < 0 else raw[start:end]
        try:
            obj = json.loads(body.strip())
            query = obj.get("query", "") if isinstance(obj, dict) else ""
        except Exception:  # noqa: BLE001
            match = re.search(r'"query"\s*:\s*"(.*?)"', body, re.S)
            query = match.group(1) if match else ""
    query = query if isinstance(query, str) else ""
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", query)
    too_long = len(words) > max_tokens
    if too_long:
        query = " ".join(words[:max_tokens])
    return {"valid": bool(query.strip()), "query": query.strip(), "length": len(words),
            "too_long": too_long, "format_reward": 1.0 if (ok and query.strip()) else 0.0}


def _zero(parsed: dict[str, Any]) -> dict[str, float]:
    out = {"score": 0.0, "retrieval_reward": 0.0, "auc_reward": 0.0,
           "format_reward": float(parsed["format_reward"]), "parse_success": float(parsed["valid"]),
           "best_rank": 0.0, "avg_query_length": float(parsed["length"]),
           "too_long_rate": float(parsed["too_long"]), "n_positives": 0.0, "aru": 0.0}
    for k in RECALL_KS:
        out[f"recall@{k}"] = 0.0
    # Every row emits every intent key: a missing key on parse-failure rows makes verl's
    # validation aggregation average a None.
    for intent in INTENTS:
        out[f"ndcg_{intent}"] = 0.0
    return out


def _ndcg_at_k(positive_ranks: np.ndarray, n_positives: int, k: int) -> float:
    """Binary-relevance NDCG@k given the 1-based ranks of the positives."""
    hits = positive_ranks[positive_ranks <= k]
    if hits.size == 0:
        return 0.0
    dcg = float(np.sum(1.0 / np.log2(hits + 1.0)))
    ideal = sum(1.0 / math.log2(i + 2.0) for i in range(min(n_positives, k)))
    return dcg / ideal if ideal > 0 else 0.0


def score_one(
    solution_str: str,
    ground_truth: str | dict,
    *,
    rank_topk: int = 500,
    max_query_tokens: int = 220,
    ndcg_weight: float = 0.6,
    auc_weight: float = 0.4,
    format_weight: float = 0.02,
    utility: str = "",
    anchors: Any = None,
    **kwargs: Any,
) -> dict[str, float]:
    # See src/rank_utility.py. `rank_topk` keeps controlling the *reported* NDCG@k only.
    aru_anchors = (parse_anchors(anchors or "esci")
                   if str(utility).lower() == "anchored" else None)
    parsed = parse_answer(solution_str, max_query_tokens)
    out = _zero(parsed)
    if not parsed["valid"]:
        return out
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    intent = str(gt.get("intent", ""))
    catalog = cache()
    positive_rows = catalog.rows_for(gt.get("positives") or [])
    if positive_rows.size == 0:
        return out

    query_vector = client().embed([query_input(parsed["query"])])[0]
    scores = catalog.scores(query_vector)
    n = int(scores.shape[0])
    positive_scores = scores[positive_rows]
    # 1-based rank of each positive against the whole catalog (ties broken pessimistically).
    ranks = 1 + np.count_nonzero(scores[None, :] > positive_scores[:, None], axis=1)
    ranks = np.sort(ranks.astype(np.int64))
    n_pos = int(ranks.size)

    ndcg = _ndcg_at_k(ranks, n_pos, int(rank_topk))
    auc = float(np.mean(1.0 - (ranks - 1) / (n - 1))) if n > 1 else 0.0
    if aru_anchors is not None:
        aru_val = aru(ranks.tolist(), n, aru_anchors)
        source = aru_val
    else:
        aru_val = 0.0
        source = float(ndcg_weight) * ndcg + float(auc_weight) * auc
    score = source + float(format_weight) * parsed["format_reward"]

    out.update({
        "score": float(score), "retrieval_reward": float(ndcg), "auc_reward": float(auc),
        "aru": float(aru_val),
        "format_reward": float(parsed["format_reward"]), "parse_success": 1.0,
        "best_rank": float(ranks[0]), "avg_query_length": float(parsed["length"]),
        "too_long_rate": float(parsed["too_long"]), "n_positives": float(n_pos),
    })
    for k in RECALL_KS:
        out[f"recall@{k}"] = float(ranks[0] <= k)
    if intent:
        out[f"ndcg_{intent}"] = float(ndcg)
    return out


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


def compute_score_single(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    return [score_one(s, g, **kwargs) for s, g in zip(solution_strs, ground_truths)]
