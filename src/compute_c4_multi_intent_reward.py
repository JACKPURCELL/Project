"""Multi-facet full-catalogue retrieval reward for Amazon-C4 GRPO.

Each generated description is embedded and ranked against the entire 1,058,417-item catalogue.
C4 gives one ground-truth item per query and **no intent labels at all**, so unlike Beauty / MIND /
ESCI every facet of a query is scored against the same single positive. Three consequences shaped
this file:

* **Collapse is structural here, not incidental.** Facets that all maximise the rank of one shared
  item have identical optima. The counter-pressure has to come from the prompt and from fusion, not
  from disjoint positives — which is exactly why the zero-shot divergence numbers were measured
  before committing to a run.
* **The linear AUC term loses its resolution at this scale.** `1 - (rank-1)/(N-1)` moves by 0.0042
  when a target goes from rank 5,000 to rank 500 — against Beauty's 44k catalogue the same jump is
  worth 0.10. `auc_weight` is therefore left low by default and `rank_topk` is set from the measured
  zero-shot rank distribution rather than copied from another task.
* **A wrong guess costs everything.** With a single positive there is no partial credit from other
  relevant items, so NDCG@k is either 1/log2(rank+1) or a flat zero.

Reward: ndcg_weight * NDCG@k + auc_weight * global-rank + format_weight * format,
minus resp_penalty_weight * response-length penalty, the last charged on the RAW generation whether
or not it parses (E1: a penalty computed from the parsed query cannot fire on the truncation
failures that actually cause the collapse).
"""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

from c4_qwen_embedding import CatalogEmbeddings, EmbeddingClient, query_input

_CACHE = None
_CLIENT = None

FACETS = ("object", "function", "constraint", "persona",
          "v1_literal", "v1_category", "v1_constraint", "single")
RECALL_KS = (10, 50, 100, 500, 1000)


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


def response_penalty(solution_str: str, weight: float, start: int, full: int) -> float:
    """Penalty on the length of the RAW generation, charged whether or not it parses."""
    if not weight:
        return 0.0
    n = len((solution_str or "").split())
    return float(min(1.0, max(0, n - int(start)) / max(1, int(full) - int(start))))


def _zero(parsed: dict[str, Any]) -> dict[str, float]:
    out = {"score": 0.0, "retrieval_reward": 0.0, "auc_reward": 0.0,
           "format_reward": float(parsed["format_reward"]), "parse_success": float(parsed["valid"]),
           "best_rank": 0.0, "avg_query_length": float(parsed["length"]),
           "too_long_rate": float(parsed["too_long"]), "resp_penalty": 0.0}
    for k in RECALL_KS:
        out[f"recall@{k}"] = 0.0
    # Every row emits every facet key: a missing key makes verl's validation aggregation
    # average a None.
    for facet in FACETS:
        out[f"ndcg_{facet}"] = 0.0
    return out


def score_one(
    solution_str: str,
    ground_truth: str | dict,
    *,
    rank_topk: int = 1000,
    max_query_tokens: int = 220,
    ndcg_weight: float = 0.6,
    auc_weight: float = 0.4,
    format_weight: float = 0.02,
    resp_penalty_weight: float = 0.0,
    resp_penalty_start: int = 180,
    resp_penalty_full: int = 300,
    **kwargs: Any,
) -> dict[str, float]:
    parsed = parse_answer(solution_str, max_query_tokens)
    out = _zero(parsed)
    resp_pen = response_penalty(solution_str, resp_penalty_weight,
                                resp_penalty_start, resp_penalty_full)
    out["resp_penalty"] = float(resp_pen)
    if not parsed["valid"]:
        # Charged even here: an unparsed rollout is usually a truncation, and scoring it a flat 0
        # makes rambling free relative to a short wrong answer.
        out["score"] = -float(resp_penalty_weight) * resp_pen
        return out

    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    facet = str(gt.get("facet", ""))
    catalog = cache()
    positive_rows = catalog.rows_for([gt.get("target")] if gt.get("target") else [])
    if positive_rows.size == 0:
        return out

    query_vector = client().embed([query_input(parsed["query"])])[0]
    scores = catalog.scores(query_vector)
    n = int(scores.shape[0])
    # 1-based rank against the whole catalogue, ties broken pessimistically.
    rank = 1 + int(np.count_nonzero(scores > scores[positive_rows[0]]))

    ndcg = 1.0 / np.log2(rank + 1.0) if rank <= int(rank_topk) else 0.0
    auc = 1.0 - (rank - 1) / (n - 1) if n > 1 else 0.0
    score = (float(ndcg_weight) * ndcg + float(auc_weight) * auc
             + float(format_weight) * parsed["format_reward"]
             - float(resp_penalty_weight) * resp_pen)

    out.update({
        "score": float(score), "retrieval_reward": float(ndcg), "auc_reward": float(auc),
        "format_reward": float(parsed["format_reward"]), "parse_success": 1.0,
        "best_rank": float(rank), "avg_query_length": float(parsed["length"]),
        "too_long_rate": float(parsed["too_long"]),
    })
    for k in RECALL_KS:
        out[f"recall@{k}"] = float(rank <= k)
    if facet:
        out[f"ndcg_{facet}"] = float(ndcg)
    return out


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    return [score_one(s, g, **kwargs) for s, g in zip(solution_strs, ground_truths)]
