"""Lucene BM25 reward for Rec-R1-style Amazon Beauty sequential GRPO."""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

from sft_common import simple_tokenize

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ppath(rel: str) -> Path:
    return PROJECT_ROOT / rel


def data_dir() -> Path:
    return Path(os.environ.get("AMAZON_PAPER_SEQ_DIR", ppath("data/processed/amazon_paper_seq")))


def lucene_index_dir() -> Path:
    return Path(os.environ.get("AMAZON_PAPER_LUCENE_INDEX", data_dir() / "lucene_index"))


def _parse_fail(partial_parse: bool = False) -> dict[str, Any]:
    return {
        "parse_success": False,
        "partial_parse": partial_parse,
        "missing_key_rate": 1.0,
        "invalid_query": True,
        "avg_query_length": 0.0,
        "too_long": False,
        "query": "",
        "has_think": False,
    }


def extract_answer_json(text: str, token_cap: int = 100) -> dict[str, Any]:
    text = text or ""
    has_think = bool(re.search(r"<think>.*?</think>", text, flags=re.DOTALL))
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
        "has_think": has_think,
    }


class LuceneBM25:
    def __init__(self, *, k1: float = 1.2, b: float = 0.75) -> None:
        from pyserini.search.lucene import LuceneSearcher

        index = lucene_index_dir()
        if not index.exists():
            raise FileNotFoundError(f"Lucene index does not exist: {index}")
        self.searcher = LuceneSearcher(str(index))
        self.searcher.set_bm25(float(k1), float(b))

    def rank_of(self, query: str, target_item: str, topk: int) -> int | None:
        hits = self.searcher.search(query, k=int(topk))
        target = str(target_item)
        for rank, hit in enumerate(hits, start=1):
            if str(hit.docid) == target:
                return rank
        return None


_RETRIEVER: LuceneBM25 | None = None


def get_retriever() -> LuceneBM25:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = LuceneBM25(
            k1=float(os.environ.get("AMAZON_PAPER_BM25_K1", "1.2")),
            b=float(os.environ.get("AMAZON_PAPER_BM25_B", "0.75")),
        )
    return _RETRIEVER


def _ndcg(rank: int | None, topk: int) -> float:
    if rank is None or rank > topk:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def _recall(rank: int | None, topk: int) -> float:
    return float(rank is not None and rank <= topk)


def _zero(parsed: dict[str, Any]) -> dict[str, float]:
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
        "think_tag_rate": float(parsed.get("has_think", False)),
        "recall@1": 0.0,
        "recall@5": 0.0,
        "recall@10": 0.0,
        "recall@50": 0.0,
        "ndcg@1": 0.0,
        "ndcg@5": 0.0,
        "ndcg@10": 0.0,
        "ndcg@50": 0.0,
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | dict,
    extra_info: dict | None = None,
    reward_topk: int = 1000,
    lambda_format: float = 0.03,
    query_token_cap: int = 100,
    **kwargs,
) -> dict[str, float]:
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    parsed = extract_answer_json(solution_str, token_cap=int(query_token_cap))
    if not parsed["parse_success"]:
        return _zero(parsed)

    rank = get_retriever().rank_of(parsed["query"], str(gt.get("target_item", "")), topk=int(reward_topk))
    retrieval_reward = _ndcg(rank, int(reward_topk))
    format_reward = 0.5 if parsed["too_long"] else 1.0
    score = retrieval_reward + float(lambda_format) * format_reward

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
        "think_tag_rate": float(parsed.get("has_think", False)),
        "recall@1": _recall(rank, 1),
        "recall@5": _recall(rank, 5),
        "recall@10": _recall(rank, 10),
        "recall@50": _recall(rank, 50),
        "ndcg@1": _ndcg(rank, 1),
        "ndcg@5": _ndcg(rank, 5),
        "ndcg@10": _ndcg(rank, 10),
        "ndcg@50": _ndcg(rank, 50),
    }
