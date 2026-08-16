"""Amazon-C4 GRPO reward through BLAIR-large, on Rec-R1's own retriever and metric.

Differences from `compute_c4_multi_intent_reward` (which scores through Qwen3-Embedding-4B), all
forced by what we measured rather than chosen:

* **BLAIR, not Qwen.** The policy has to be optimised against the retriever it will be evaluated
  on. Register turned out to be retriever-specific: the identical review-style rewrite keeps 93% of
  the raw query's NDCG@100 under BLAIR but only 43% under Qwen3-Embedding-4B.
* **NDCG@1000 as the reward, NDCG@100 as the metric** — the pairing Rec-R1 reports, and independently
  what our measured rank distribution asks for.
* **The encoder runs on CPU.** It is 355M parameters and 73 ms/query there, against 43 ms to score
  the 1M catalogue, so the reward workers stay off the GPUs the trainer is using.

One ground-truth item per query and no intent labels anywhere, so every lane of a query is scored
against the same single positive — collapse pressure is structural and has to be carried by the
prompts and the fusion, not by disjoint positives.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np

from blair_embedding import BlairCatalog, BlairEncoder

_CAT = None
_ENC = None

LANES = ("rev_use", "rev_problem", "rev_spec", "rev_compare",
         "v1_literal", "v1_category", "v1_constraint", "rev_single", "single")
RECALL_KS = (10, 50, 100, 500, 1000)


def catalog() -> BlairCatalog:
    global _CAT
    if _CAT is None:
        _CAT = BlairCatalog(os.environ.get("C4_BLAIR_CACHE"))
    return _CAT


def encoder() -> BlairEncoder:
    global _ENC
    if _ENC is None:
        _ENC = BlairEncoder(device=os.environ.get("BLAIR_REWARD_DEVICE", "cpu"),
                            dtype="float32")
    return _ENC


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
            m = re.search(r'"query"\s*:\s*"(.*?)"', body, re.S)
            query = m.group(1) if m else ""
    query = query if isinstance(query, str) else ""
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", query)
    too_long = len(words) > max_tokens
    if too_long:
        query = " ".join(words[:max_tokens])
    return {"valid": bool(query.strip()), "query": query.strip(), "length": len(words),
            "too_long": too_long, "format_reward": 1.0 if (ok and query.strip()) else 0.0}


def response_penalty(solution_str: str, weight: float, start: int, full: int) -> float:
    """Penalty on the RAW generation length, charged whether or not it parses — a penalty read off
    the parsed query can never fire on the truncations that actually cause a collapse."""
    if not weight:
        return 0.0
    n = len((solution_str or "").split())
    return float(min(1.0, max(0, n - int(start)) / max(1, int(full) - int(start))))


def _zero(parsed: dict[str, Any]) -> dict[str, float]:
    out = {"score": 0.0, "retrieval_reward": 0.0, "auc_reward": 0.0,
           "format_reward": float(parsed["format_reward"]), "parse_success": float(parsed["valid"]),
           "best_rank": 0.0, "avg_query_length": float(parsed["length"]),
           "too_long_rate": float(parsed["too_long"]), "resp_penalty": 0.0, "ndcg100": 0.0}
    for k in RECALL_KS:
        out[f"recall@{k}"] = 0.0
    for lane in LANES:
        out[f"ndcg_{lane}"] = 0.0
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
    pen = response_penalty(solution_str, resp_penalty_weight,
                           resp_penalty_start, resp_penalty_full)
    out["resp_penalty"] = float(pen)
    if not parsed["valid"]:
        out["score"] = -float(resp_penalty_weight) * pen
        return out

    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    lane = str(gt.get("facet", ""))
    cat = catalog()
    rows = cat.rows_for([gt.get("target")] if gt.get("target") else [])
    if rows.size == 0:
        return out

    qv = encoder().encode([parsed["query"]])[0]
    scores = cat.scores(qv)
    n = int(scores.shape[0])
    rank = 1 + int(np.count_nonzero(scores > scores[rows[0]]))

    ndcg = 1.0 / np.log2(rank + 1.0) if rank <= int(rank_topk) else 0.0
    auc = 1.0 - (rank - 1) / (n - 1) if n > 1 else 0.0
    score = (float(ndcg_weight) * ndcg + float(auc_weight) * auc
             + float(format_weight) * parsed["format_reward"]
             - float(resp_penalty_weight) * pen)

    out.update({
        "score": float(score), "retrieval_reward": float(ndcg), "auc_reward": float(auc),
        "format_reward": float(parsed["format_reward"]), "parse_success": 1.0,
        "best_rank": float(rank), "avg_query_length": float(parsed["length"]),
        "too_long_rate": float(parsed["too_long"]),
        # The reported metric, tracked separately from the reward's own @1000 cutoff.
        "ndcg100": float(1.0 / np.log2(rank + 1.0)) if rank <= 100 else 0.0,
    })
    for k in RECALL_KS:
        out[f"recall@{k}"] = float(rank <= k)
    if lane:
        out[f"ndcg_{lane}"] = float(ndcg)
    return out


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    return [score_one(s, g, **kwargs) for s, g in zip(solution_strs, ground_truths)]
