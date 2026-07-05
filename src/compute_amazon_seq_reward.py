"""Custom reward for Amazon Beauty single-query sequential GRPO."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import bm25_scores, simple_tokenize  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ppath(rel: str) -> Path:
    return PROJECT_ROOT / rel


def _parse_fail(partial_parse: bool = False) -> dict[str, Any]:
    return {
        "parse_success": False,
        "partial_parse": partial_parse,
        "missing_key_rate": 1.0,
        "invalid_query": True,
        "avg_query_length": 0.0,
        "too_long": False,
        "query": "",
    }


def extract_answer_json(text: str, token_cap: int = 80) -> dict[str, Any]:
    text = text or ""
    start = text.find("<answer>")
    if start < 0:
        return _parse_fail()
    start += len("<answer>")
    end = text.find("</answer>", start)
    partial = end < 0
    body = text[start:] if partial else text[start:end]
    try:
        obj = json.loads(body.strip())
    except Exception:  # noqa: BLE001
        return _parse_fail(partial_parse=partial)
    if not isinstance(obj, dict):
        return _parse_fail(partial_parse=partial)

    keys = set(obj)
    q = obj.get("query")
    ok = isinstance(q, str)
    query = q.strip() if ok else ""
    toks = simple_tokenize(query)
    too_long = len(toks) > token_cap
    if too_long:
        query = " ".join(toks[:token_cap])
    invalid = (not ok) or (not query)
    return {
        "parse_success": keys == {"query"} and not invalid,
        "partial_parse": partial,
        "missing_key_rate": 0.0 if keys == {"query"} else 1.0,
        "invalid_query": invalid,
        "avg_query_length": float(min(len(toks), token_cap)) if not invalid else 0.0,
        "too_long": too_long,
        "query": query,
    }


class FrozenAmazonBM25:
    def __init__(self) -> None:
        docs = pd.read_parquet(
            ppath("data/processed/amazon_v2/amazon_v2_item_docs.parquet"),
            columns=["item_id", "cat_fine", "doc_text"],
        )
        docs = docs.dropna(subset=["item_id", "doc_text"]).drop_duplicates("item_id")
        self.doc_text = dict(zip(docs["item_id"].astype(str), docs["doc_text"].astype(str)))
        self.cat_of = dict(zip(docs["item_id"].astype(str), docs["cat_fine"].fillna("").astype(str)))
        self.token_cache: dict[str, list[str]] = {}

    def doc_tokens(self, item_id: str) -> list[str]:
        if item_id not in self.token_cache:
            self.token_cache[item_id] = simple_tokenize(self.doc_text.get(item_id, ""))
        return self.token_cache[item_id]

    def rank(self, query: str, pool: list[str]) -> list[str]:
        pool = [str(p) for p in pool if str(p) in self.doc_text]
        if not pool:
            return []
        scores = bm25_scores(simple_tokenize(query), [self.doc_tokens(p) for p in pool])
        return [pool[i] for i in np.argsort(-np.asarray(scores, dtype=np.float32))]


_RETRIEVER: FrozenAmazonBM25 | None = None


def get_retriever() -> FrozenAmazonBM25:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = FrozenAmazonBM25()
    return _RETRIEVER


def _rank_of(ranked: list[str], target: str) -> int | None:
    for i, item in enumerate(ranked, start=1):
        if item == target:
            return i
    return None


def _ndcg(rank: int | None, topk: int) -> float:
    if rank is None or rank > topk:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def _recall(rank: int | None, topk: int) -> float:
    return float(rank is not None and rank <= topk)


def _category_topk(ranked: list[str], target_cat: str, topk: int, retriever: FrozenAmazonBM25) -> float:
    if not ranked or not target_cat:
        return 0.0
    top = ranked[:topk]
    return sum(1 for item in top if retriever.cat_of.get(item, "") == target_cat) / max(1, len(top))


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | dict,
    extra_info: dict | None = None,
    reward_topk: int = 50,
    lambda_format: float = 0.05,
    query_token_cap: int = 80,
    **kwargs,
) -> dict[str, float]:
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    parsed = extract_answer_json(solution_str, token_cap=int(query_token_cap))
    if not parsed["parse_success"]:
        return {
            "score": 0.0,
            "retrieval_reward": 0.0,
            "format_reward": 0.0,
            "rank": 0.0,
            "parse_success": float(parsed["parse_success"]),
            "partial_parse_rate": float(parsed["partial_parse"]),
            "missing_key_rate": float(parsed["missing_key_rate"]),
            "invalid_query_rate": float(parsed["invalid_query"]),
            "avg_query_length": float(parsed["avg_query_length"]),
            "too_long_rate": float(parsed["too_long"]),
            "recall@1": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "recall@50": 0.0,
            "ndcg@1": 0.0,
            "ndcg@5": 0.0,
            "ndcg@10": 0.0,
            "ndcg@50": 0.0,
            "category@10": 0.0,
            "category@50": 0.0,
        }

    target = str(gt.get("target_item", ""))
    pool = list(gt.get("pool", []) or [])
    retriever = get_retriever()
    ranked = retriever.rank(parsed["query"], pool)
    rank = _rank_of(ranked, target)
    retrieval_reward = _ndcg(rank, int(reward_topk))
    format_reward = 1.0
    if parsed["too_long"]:
        format_reward = 0.5
    score = retrieval_reward + float(lambda_format) * format_reward
    target_cat = str(gt.get("target_cat", ""))

    return {
        "score": float(score),
        "retrieval_reward": float(retrieval_reward),
        "format_reward": float(format_reward),
        "rank": float(rank or 0),
        "parse_success": float(parsed["parse_success"]),
        "partial_parse_rate": float(parsed["partial_parse"]),
        "missing_key_rate": float(parsed["missing_key_rate"]),
        "invalid_query_rate": float(parsed["invalid_query"]),
        "avg_query_length": float(parsed["avg_query_length"]),
        "too_long_rate": float(parsed["too_long"]),
        "recall@1": _recall(rank, 1),
        "recall@5": _recall(rank, 5),
        "recall@10": _recall(rank, 10),
        "recall@50": _recall(rank, 50),
        "ndcg@1": _ndcg(rank, 1),
        "ndcg@5": _ndcg(rank, 5),
        "ndcg@10": _ndcg(rank, 10),
        "ndcg@50": _ndcg(rank, 50),
        "category@10": _category_topk(ranked, target_cat, 10, retriever),
        "category@50": _category_topk(ranked, target_cat, 50, retriever),
    }
