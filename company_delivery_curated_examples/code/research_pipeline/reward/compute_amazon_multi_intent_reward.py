"""Multi-intent full-catalog retrieval reward for Amazon Beauty GRPO.

Single target ranked against the full ~44k embedded pool. Reward combines:
  - NDCG@500 (truncated: 1/log2(rank+1) if rank<=500 else 0) — aligns with the eval cutoff
  - AUC (dense): with one positive vs N-1 negatives, AUC = 1 - (rank-1)/(N-1). This is a
    smooth function of rank that gives gradient even when the target is far outside top-500
    (the huge-pool cold-start signal NDCG can't provide).
  - format bonus.

reward = ndcg_weight * ndcg@500 + auc_weight * auc + format_weight * format
Defaults: 0.6 / 0.4 / 0.02 (mirrors the MIND v6 AUC-reward design).
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from amazon_qwen_embedding import EmbeddingClient, ProductEmbeddingCache, query_input
from rank_utility import aru, parse_anchors

_CACHE = None
_CLIENT = None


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


def parse_answer(text: str, max_tokens: int = 220) -> dict[str, Any]:
    import re
    raw = text or ""
    s = raw.find("<answer>")
    ok = s >= 0
    if ok:
        s += len("<answer>")
        e = raw.find("</answer>", s)
        body = raw[s:] if e < 0 else raw[s:e]
        try:
            obj = json.loads(body.strip())
            q = obj.get("query", "") if isinstance(obj, dict) else ""
        except Exception:
            m = re.search(r'"query"\s*:\s*"(.*?)"', body, re.S)
            q = m.group(1) if m else ""
    else:
        q = ""
    q = q if isinstance(q, str) else ""
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", q)
    too_long = len(words) > max_tokens
    if too_long:
        q = " ".join(words[:max_tokens])
    return {"valid": bool(q.strip()), "query": q.strip(), "length": len(words),
            "too_long": too_long, "format_reward": 1.0 if (ok and q.strip()) else 0.0}


def response_penalty(solution_str: str, weight: float, start: int, full: int) -> float:
    """Penalty on the length of the RAW generation, charged whether or not it parses.

    This is the one that matters. `too_long_rate` and the parsed-query penalty both measure the
    *extracted query*, so they are structurally blind to the failure that actually killed the
    Beauty single-query baseline: a generation that rambles past the 384-token response cap, never
    emits `</answer>`, and therefore has no parsed query to measure. In the original run
    `too_long_rate` reads 0.000 at every step while format validity falls 0.977 -> 0.109.

    Charged before the validity check, so a rollout that runs long and fails to parse is penalised
    for running long *in addition* to scoring zero — which is the gradient that was missing.
    """
    if not weight:
        return 0.0
    n = len((solution_str or "").split())
    return float(min(1.0, max(0, n - int(start)) / max(1, int(full) - int(start))))


def _zero(parsed):
    out = {"score": 0.0, "retrieval_reward": 0.0, "auc_reward": 0.0, "len_penalty": 0.0,
           "resp_penalty": 0.0, "resp_words": 0.0,
           "format_reward": float(parsed["format_reward"]),
           "parse_success": float(parsed["valid"]), "target_rank": 0.0, "avg_query_length": float(parsed["length"]),
           "too_long_rate": float(parsed["too_long"])}
    for k in (10, 50, 100, 500, 2000):
        out[f"recall@{k}"] = 0.0
    # "single" included so the single-query ablation always emits the same key set:
    # a missing key on parse-failure rows makes verl's validation aggregation divide None.
    for it in ("personalized", "complementary", "trending", "brand_loyalty", "single"):
        out[f"ndcg_{it}"] = 0.0
    out["aru"] = 0.0
    return out


def score_one(
    solution_str: str,
    ground_truth: str | dict,
    *,
    rank_topk: int = 500,
    max_query_tokens: int = 220,
    ndcg_weight: float = 0.6,
    auc_weight: float = 0.4,
    format_weight: float = 0.02,
    len_penalty_weight: float = 0.0,
    len_penalty_start: int = 120,
    resp_penalty_weight: float = 0.0,
    resp_penalty_start: int = 120,
    resp_penalty_full: int = 300,
    utility: str = "",
    anchors: Any = None,
    **kwargs: Any,
) -> dict[str, float]:
    # See src/rank_utility.py. `rank_topk` keeps controlling the *reported* NDCG@k only.
    aru_anchors = (parse_anchors(anchors or "amazon")
                   if str(utility).lower() == "anchored" else None)
    parsed = parse_answer(solution_str, max_query_tokens)
    out = _zero(parsed)
    resp_pen = response_penalty(solution_str, resp_penalty_weight, resp_penalty_start,
                                resp_penalty_full)
    out["resp_penalty"] = resp_pen
    out["resp_words"] = float(len((solution_str or "").split()))
    if not parsed["valid"]:
        # The failing rollouts land here. They must still pay for length, or nothing pushes back
        # on the drift that got them here.
        out["score"] = -float(resp_penalty_weight) * resp_pen
        return out
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    intent = str(gt.get("intent", ""))
    item_cache = cache()
    target_index = item_cache.target_index(str(gt.get("target_item", "")))
    if target_index is None:
        return out

    query_vector = client().embed([query_input(parsed["query"])])[0]
    scores = np.asarray(item_cache.embeddings @ query_vector, dtype=np.float32)
    positive = float(scores[target_index])
    n = len(scores)
    rank = 1 + int(np.count_nonzero(scores > positive))  # 1-based rank of target
    ndcg = 1.0 / math.log2(rank + 1) if rank <= int(rank_topk) else 0.0
    auc = 1.0 - (rank - 1) / (n - 1) if n > 1 else 0.0  # dense: target beats this fraction of pool

    if aru_anchors is not None:
        aru_val = aru([rank], n, aru_anchors)
        source = aru_val
    else:
        aru_val = 0.0
        source = float(ndcg_weight) * ndcg + float(auc_weight) * auc
    # E1: opt-in linear length penalty. Off by default (weight 0), so every published arm is
    # byte-identical. Without it there is no gradient against drifting longer — an over-long query
    # is silently clipped to `max_query_tokens` and scored normally — until the response hits the
    # 384-token cap, `</answer>` is never emitted, and the score falls off a cliff to 0. That is
    # what collapsed the Beauty single-query baseline between step 240 and step 400 (val format
    # validity 0.977 -> 0.109, mean response length 61 -> 328 tokens).
    len_pen = (max(0, parsed["length"] - int(len_penalty_start)) / max(1, int(max_query_tokens) - int(len_penalty_start))
               if len_penalty_weight else 0.0)
    score = (source + float(format_weight) * parsed["format_reward"]
             - float(len_penalty_weight) * min(1.0, len_pen)
             - float(resp_penalty_weight) * resp_pen)
    out["len_penalty"] = float(min(1.0, len_pen))
    out.update({
        "score": float(score), "retrieval_reward": float(ndcg), "auc_reward": float(auc),
        "aru": float(aru_val),
        "format_reward": float(parsed["format_reward"]), "parse_success": 1.0,
        "target_rank": float(rank), "avg_query_length": float(parsed["length"]),
        "too_long_rate": float(parsed["too_long"]),
    })
    for k in (10, 50, 100, 500, 2000):
        out[f"recall@{k}"] = float(rank <= k)
    if intent:
        out[f"ndcg_{intent}"] = float(ndcg)
    return out


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


def compute_score_single(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


# verl batch entry point
def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    return [score_one(s, g, **kwargs) for s, g in zip(solution_strs, ground_truths)]
