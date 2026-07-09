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


BOOLEAN_WORDS = {"and", "or", "not"}
GENERIC_COMPONENTS = {
    "best",
    "popular",
    "good",
    "great",
    "product",
    "products",
    "item",
    "items",
    "beauty",
    "personal care",
}


def extract_query_components(query: str, *, max_components: int = 8, max_component_tokens: int = 6) -> list[str]:
    """Extract retrieval components from a generated Boolean-ish query.

    Quoted phrases are preferred because the prompt encourages Boolean query groups. If a
    model emits unquoted text, fall back to splitting around Boolean operators and punctuation.
    """
    query = re.sub(r"\s+", " ", query or "").strip()
    if not query:
        return []

    parts = [m.group(1).strip() for m in re.finditer(r'"([^"]+)"', query)]
    if not parts:
        rough = re.sub(r"[(){}\[\]]", " ", query)
        parts = re.split(r"\bAND\b|\bOR\b|[;,/|]+", rough, flags=re.IGNORECASE)

    components: list[str] = []
    seen: set[str] = set()
    for raw in parts:
        toks = [t for t in simple_tokenize(raw) if t.lower() not in BOOLEAN_WORDS]
        if not toks:
            continue
        toks = toks[: int(max_component_tokens)]
        comp = " ".join(toks).strip()
        norm = comp.lower()
        if len(norm) < 3 or norm in GENERIC_COMPONENTS or norm in seen:
            continue
        seen.add(norm)
        components.append(comp)
        if len(components) >= int(max_components):
            break
    return components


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
        "component_reward": 0.0,
        "best_component_ndcg": 0.0,
        "top_component_ndcg": 0.0,
        "mean_component_ndcg": 0.0,
        "component_count": 0.0,
        "component_gate": 0.0,
        "useful_component_rate": 0.0,
        "noisy_component_rate": 0.0,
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
    lambda_component: float = 0.0,
    lambda_component_noise: float = 0.0,
    max_components: int = 8,
    min_component_count: int = 1,
    component_topn: int = 3,
    query_token_cap: int = 100,
    **kwargs,
) -> dict[str, float]:
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    parsed = extract_answer_json(solution_str, token_cap=int(query_token_cap))
    if not parsed["parse_success"]:
        return _zero(parsed)

    retriever = get_retriever()
    target_item = str(gt.get("target_item", ""))
    rank = retriever.rank_of(parsed["query"], target_item, topk=int(reward_topk))
    retrieval_reward = _ndcg(rank, int(reward_topk))
    format_reward = 0.5 if parsed["too_long"] else 1.0

    components = extract_query_components(parsed["query"], max_components=int(max_components))
    component_ndcgs: list[float] = []
    for comp in components:
        comp_rank = retriever.rank_of(comp, target_item, topk=int(reward_topk))
        component_ndcgs.append(_ndcg(comp_rank, int(reward_topk)))
    if component_ndcgs:
        sorted_ndcg = sorted(component_ndcgs, reverse=True)
        topn = max(1, min(int(component_topn), len(sorted_ndcg)))
        top_component_ndcg = float(sum(sorted_ndcg[:topn]) / topn)
        best_component_ndcg = float(sorted_ndcg[0])
        mean_component_ndcg = float(sum(component_ndcgs) / len(component_ndcgs))
        useful_component_rate = float(sum(v > 0.0 for v in component_ndcgs) / len(component_ndcgs))
        noisy_component_rate = float(sum(v <= 0.0 for v in component_ndcgs) / len(component_ndcgs))
    else:
        top_component_ndcg = 0.0
        best_component_ndcg = 0.0
        mean_component_ndcg = 0.0
        useful_component_rate = 0.0
        noisy_component_rate = 0.0
    component_gate = float(len(components) >= int(min_component_count))
    component_reward = top_component_ndcg * component_gate

    # Keep noisy_component_rate as a diagnostic only. Penalizing it directly caused
    # the policy to shorten or invalidate queries instead of improving retrieval.
    _ = lambda_component_noise
    score = (
        retrieval_reward
        + float(lambda_format) * format_reward
        + float(lambda_component) * component_reward
    )

    return {
        "score": float(score),
        "retrieval_reward": float(retrieval_reward),
        "component_reward": float(component_reward),
        "best_component_ndcg": float(best_component_ndcg),
        "top_component_ndcg": float(top_component_ndcg),
        "mean_component_ndcg": float(mean_component_ndcg),
        "component_count": float(len(components)),
        "component_gate": float(component_gate),
        "useful_component_rate": float(useful_component_rate),
        "noisy_component_rate": float(noisy_component_rate),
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
