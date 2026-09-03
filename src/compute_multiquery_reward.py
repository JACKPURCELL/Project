"""Taxonomy-free MultiQuery reward: one generation emits m queries, scored on the fused list.

The labelled arm scores one lane against that row's own intent target. Here there is no intent, so
there is no lane to route to; the reward is the target's rank in the list the m lanes produce
together, under the same per-intent round-robin the paper reports at evaluation time. Training
objective and evaluation metric are therefore the same quantity, which is what stops a loss from
being blamed on a mismatch between them.

Reward composition is byte-identical to the labelled arm (0.6 NDCG@500 + 0.4 dense AUC + format);
only the rank fed into it changes, from a single lane's rank to the fused one.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from amazon_qwen_embedding import EmbeddingClient, ProductEmbeddingCache, query_input

_TOK = None


def _clip_tokens(text: str, limit: int = 440) -> str:
    """Clip to the retriever's token budget, not a word count.

    The server runs with max-model-len 512. A word cap is not a safe proxy: degenerate
    numeric output tokenises at well under two characters per token, so 220 "words" of it
    reached 1049 tokens and the embed call failed with HTTP 400, taking the whole step down.
    """
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-4B")
    ids = _TOK(text, add_special_tokens=False)["input_ids"]
    return text if len(ids) <= limit else _TOK.decode(ids[:limit])

_CACHE = None
_CLIENT = None
TOP = 1000          # fusion depth, matching the evaluation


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


def parse_queries(text: str, m: int, max_tokens: int = 220) -> dict[str, Any]:
    """Numbered lines inside an <answer> block.

    A JSON contract was tried first and rejected on measurement: on 64 training prompts the base
    model emits m well-formed queries on 73% of generations under JSON and 100% under numbered
    lines, at either temperature. Under GRPO the shortfall is not cosmetic — a rollout short of m
    queries scores zero, so the group advantage would be dominated by format noise.

    A short list is never padded. Padding would let a degenerate generation collect a full-length
    reward, and because round-robin over fewer lanes dilutes less, it would actively reward
    emitting fewer queries.
    """
    import re
    raw = text or ""
    s = raw.find("<answer>")
    fmt = 0.0
    qs: list[str] = []
    if s >= 0:
        s += len("<answer>")
        e = raw.find("</answer>", s)
        fmt = 1.0 if e >= 0 else 0.0
        body = raw[s:] if e < 0 else raw[s:e]
        # Numbered lines are what the prompt asks for, but the model sometimes answers in the JSON
        # shape its pretraining prefers. Both express the same thing — m distinct queries — so both
        # are accepted and whichever yields more is used. Rejecting a well-formed JSON answer would
        # score the arm on syntax rather than on retrieval.
        lines = []
        for ln in body.strip().split("\n"):
            q = re.sub(r"^\s*\d+[.)]\s*", "", ln).strip().strip('",')
            if len(q) > 15 and not q.lstrip().startswith(("{", "}", "[", "]")):
                lines.append(q)
        as_json = []
        try:
            obj = json.loads(body.strip())
            if isinstance(obj, dict) and isinstance(obj.get("queries"), list):
                as_json = [x.strip() for x in obj["queries"] if isinstance(x, str) and x.strip()]
        except Exception:  # noqa: BLE001
            as_json = [x for x in re.findall(r'"((?:[^"\\]|\\.){20,})"', body)]
        qs = (as_json if len(as_json) > len(lines) else lines)
        qs = [" ".join(re.findall(r"\S+", q)[:max_tokens]) for q in qs]
    qs = qs[:m]
    lens = [len(re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", q)) for q in qs]
    return {"queries": qs, "valid": len(qs) == m, "format_reward": fmt,
            "length": float(np.mean(lens)) if lens else 0.0,
            "n_queries": len(qs)}


def fused_rank(lists: list[np.ndarray], target: int) -> int:
    """Target's 1-based position under the per-intent round-robin: each lane in turn contributes
    its next item that no lane has contributed yet. 0 means it never surfaces within TOP."""
    ptr = [0] * len(lists)
    seen: set[int] = set()
    pos = 0
    while True:
        progressed = False
        for j, ids in enumerate(lists):
            while ptr[j] < len(ids):
                x = int(ids[ptr[j]]); ptr[j] += 1
                if x not in seen:
                    seen.add(x); pos += 1
                    if x == target:
                        return pos
                    progressed = True
                    break
        if not progressed:
            return 0


def score_one(solution_str: str, ground_truth: str | dict, *, m: int = 4,
              rank_topk: int = 500, max_query_tokens: int = 220,
              ndcg_weight: float = 0.6, auc_weight: float = 0.4,
              format_weight: float = 0.02, **kwargs: Any) -> dict[str, float]:
    p = parse_queries(solution_str, m, max_query_tokens)
    out = {"score": 0.0, "retrieval_reward": 0.0, "auc_reward": 0.0,
           "format_reward": float(p["format_reward"]), "parse_success": 0.0,
           "target_rank": 0.0, "avg_query_length": float(p["length"]),
           "n_queries": float(p["n_queries"])}
    # A short answer is scored on the lanes it did produce rather than zeroed. Zeroing built a
    # format cliff: ~70% of rollouts landed on it, most GRPO groups came out all-zero, and the arm
    # was judged on syntax instead of retrieval. The coverage factor below keeps m lanes strictly
    # better than fewer, so partial credit never rewards emitting fewer queries.
    if p["n_queries"] == 0:
        return out
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    item_cache = cache()
    ti = item_cache.target_index(str(gt.get("target_item", "")))
    if ti is None:
        return out

    # one batched embed call and one matmul with m columns, so the m lanes cost barely more than one
    coverage = float(p["n_queries"]) / float(m)
    qv = np.asarray(client().embed([query_input(_clip_tokens(q)) for q in p["queries"]]),
                    dtype=np.float32)
    scores = np.asarray(item_cache.embeddings @ qv.T, dtype=np.float32)   # (N, m)
    n = scores.shape[0]
    k = min(TOP, n)
    lists = [np.argpartition(-scores[:, j], k - 1)[:k] for j in range(scores.shape[1])]
    lists = [ids[np.argsort(-scores[ids, j])] for j, ids in enumerate(lists)]
    rank = fused_rank(lists, int(ti))
    per_lane = [1 + int(np.count_nonzero(scores[:, j] > scores[ti, j])) for j in range(scores.shape[1])]

    if rank == 0:                       # outside the fused depth: fall back to the best lane's rank
        rank = min(per_lane)
    ndcg = 1.0 / math.log2(rank + 1) if rank <= int(rank_topk) else 0.0
    auc = 1.0 - (rank - 1) / (n - 1) if n > 1 else 0.0
    out.update({
        "score": (float(ndcg_weight) * ndcg + float(auc_weight) * auc
                  + float(format_weight) * p["format_reward"]) * coverage,
        "retrieval_reward": float(ndcg), "auc_reward": float(auc), "parse_success": float(p["valid"]), "coverage": coverage,
        "target_rank": float(rank), "best_lane_rank": float(min(per_lane)),
        "lane_rank_spread": float(max(per_lane) - min(per_lane)),
    })
    for kk in (10, 50, 100, 500, 2000):
        out[f"recall@{kk}"] = float(rank <= kk)
    return out


def compute_score_single(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    return [score_one(s, g, **kwargs) for s, g in zip(solution_strs, ground_truths)]
