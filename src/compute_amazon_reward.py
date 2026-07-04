"""Custom reward for Amazon Beauty direct-GRPO joint JSON responses."""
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
from amazon_direct_rl_prompt import JSON_KEYS  # noqa: E402
from sft_common import bm25_scores, simple_tokenize  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent

KEY_TO_SOURCE = {
    "Personalized": "personalized",
    "Exploratory": "exploratory",
    "Trending": "trending",
}


def ppath(rel: str) -> Path:
    return PROJECT_ROOT / rel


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

    key_set = set(JSON_KEYS)
    missing = [k for k in JSON_KEYS if k not in obj]
    extra = [k for k in obj if k not in key_set]
    queries: dict[str, str] = {}
    valid: dict[str, bool] = {}
    too_long: dict[str, bool] = {}
    lengths = []
    for k in JSON_KEYS:
        v = obj.get(k)
        ok = isinstance(v, str)
        q = v.strip() if ok else ""
        toks = simple_tokenize(q)
        long = len(toks) > token_cap
        if long:
            q = " ".join(toks[:token_cap])
        ok = ok and bool(q)
        queries[k] = q
        valid[k] = ok
        too_long[k] = long
        lengths.append(min(len(toks), token_cap) if ok else 0)

    norm = [re.sub(r"\s+", " ", queries[k].lower()).strip() for k in JSON_KEYS if valid[k]]
    duplicate = len(norm) != len(set(norm)) if norm else False
    missing_key_rate = (len(missing) + len(extra)) / max(1, len(JSON_KEYS))
    invalid_source_rate = sum(1 for k in JSON_KEYS if not valid[k]) / len(JSON_KEYS)
    too_long_rate = sum(1 for k in JSON_KEYS if too_long[k]) / len(JSON_KEYS)
    return {
        "parse_success": len(missing) == 0 and len(extra) == 0 and invalid_source_rate == 0,
        "partial_parse": partial,
        "missing_key_rate": missing_key_rate,
        "invalid_source_rate": invalid_source_rate,
        "avg_query_length": float(np.mean(lengths)) if lengths else 0.0,
        "too_long_rate": too_long_rate,
        "duplicate_source_query": duplicate,
        "queries": queries,
        "valid": valid,
        "too_long": too_long,
    }


def _parse_fail(partial_parse: bool = False) -> dict[str, Any]:
    return {
        "parse_success": False,
        "partial_parse": partial_parse,
        "missing_key_rate": 1.0,
        "invalid_source_rate": 1.0,
        "avg_query_length": 0.0,
        "too_long_rate": 0.0,
        "duplicate_source_query": False,
        "queries": {k: "" for k in JSON_KEYS},
        "valid": {k: False for k in JSON_KEYS},
        "too_long": {k: False for k in JSON_KEYS},
    }


class FrozenAmazonBM25:
    def __init__(self) -> None:
        docs = pd.read_parquet(
            ppath("data/processed/amazon_v2/amazon_v2_item_docs.parquet"),
            columns=["item_id", "cat_fine", "brand", "doc_text"],
        )
        docs = docs.dropna(subset=["item_id", "doc_text"]).drop_duplicates("item_id")
        self.doc_text = dict(zip(docs["item_id"].astype(str), docs["doc_text"].astype(str)))
        self.cat_of = dict(zip(docs["item_id"].astype(str), docs["cat_fine"].fillna("").astype(str)))
        self.brand_of = dict(zip(docs["item_id"].astype(str), docs["brand"].fillna("").astype(str)))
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


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | dict,
    extra_info: dict | None = None,
    retrieval_metric: str = "ndcg",
    topk: int = 5,
    lambda_format: float = 0.1,
    lambda_cross: float = 0.1,
    dense_category_weight: float = 0.3,
    query_token_cap: int = 80,
    **kwargs,
) -> dict[str, float]:
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    parsed = extract_answer_json(solution_str, token_cap=int(query_token_cap))
    retriever = get_retriever()

    per_source_recall: dict[str, float | None] = {}
    per_source_ndcg: dict[str, float | None] = {}
    per_source_category: dict[str, float | None] = {}
    applicable_scores = []
    category_scores = []
    hit_union = set()
    all_targets = []
    metric = (retrieval_metric or "ndcg").lower()
    if metric not in {"ndcg", "recall"}:
        metric = "ndcg"

    for key in JSON_KEYS:
        src = KEY_TO_SOURCE[key]
        targets = list(gt.get("source_targets", {}).get(src, []) or [])
        all_targets.extend(targets)
        if not targets:
            per_source_recall[src] = None
            per_source_ndcg[src] = None
            per_source_category[src] = None
            continue
        if not parsed["valid"][key]:
            per_source_recall[src] = 0.0
            per_source_ndcg[src] = 0.0
            per_source_category[src] = 0.0
            applicable_scores.append(0.0)
            category_scores.append(0.0)
            continue
        q = parsed["queries"][key]
        hits = 0
        ndcg_sum = 0.0
        cat_sum = 0.0
        for t in targets:
            pool = gt.get("pool_by_target", {}).get(t, [])
            ranked = retriever.rank(q, pool)
            rank = _rank_of(ranked, t)
            ok = rank is not None and rank <= topk
            hits += int(ok)
            if ok:
                hit_union.add(t)
                ndcg_sum += 1.0 / math.log2(rank + 1)
            cat_sum += category_topk_score(ranked, retriever.cat_of.get(t, ""), topk)
        recall = hits / max(1, len(targets))
        ndcg = ndcg_sum / max(1, len(targets))
        category_score = cat_sum / max(1, len(targets))
        per_source_recall[src] = recall
        per_source_ndcg[src] = ndcg
        per_source_category[src] = category_score
        exact_score = ndcg if metric == "ndcg" else recall
        exact_weight = max(0.0, 1.0 - float(dense_category_weight))
        blended = exact_weight * exact_score + float(dense_category_weight) * category_score
        applicable_scores.append(blended)
        category_scores.append(category_score)

    retrieval_reward = float(np.mean(applicable_scores)) if applicable_scores else 0.0
    exact_retrieval_reward = float(np.mean([v for v in per_source_ndcg.values() if v is not None])) if any(v is not None for v in per_source_ndcg.values()) else 0.0
    category_reward = float(np.mean(category_scores)) if category_scores else 0.0
    format_rate = 1.0 - float(parsed["invalid_source_rate"])
    if parsed["too_long_rate"] > 0:
        format_rate *= max(0.0, 1.0 - float(parsed["too_long_rate"]))
    cross_score = source_cross_score(parsed["queries"], parsed["valid"])
    aggregate_union_recall = len(hit_union) / max(1, len(set(all_targets)))
    score = retrieval_reward + float(lambda_format) * format_rate + float(lambda_cross) * cross_score

    return {
        "score": float(score),
        "retrieval_reward": retrieval_reward,
        "exact_retrieval_reward": exact_retrieval_reward,
        "category_reward": category_reward,
        "retrieval_ndcg": exact_retrieval_reward,
        "format_reward": float(format_rate),
        "cross_reward": float(cross_score),
        "aggregate_union_recall": float(aggregate_union_recall),
        "parse_success": float(parsed["parse_success"]),
        "partial_parse_rate": float(parsed["partial_parse"]),
        "missing_key_rate": float(parsed["missing_key_rate"]),
        "invalid_source_rate": float(parsed["invalid_source_rate"]),
        "avg_query_length": float(parsed["avg_query_length"]),
        "too_long_rate": float(parsed["too_long_rate"]),
        "duplicate_source_query_rate": float(parsed["duplicate_source_query"]),
        "recall_personalized": float(per_source_recall["personalized"] or 0.0),
        "recall_exploratory": float(per_source_recall["exploratory"] or 0.0),
        "recall_trending": float(per_source_recall["trending"] or 0.0),
        "ndcg_personalized": float(per_source_ndcg["personalized"] or 0.0),
        "ndcg_exploratory": float(per_source_ndcg["exploratory"] or 0.0),
        "ndcg_trending": float(per_source_ndcg["trending"] or 0.0),
        "category_personalized": float(per_source_category["personalized"] or 0.0),
        "category_exploratory": float(per_source_category["exploratory"] or 0.0),
        "category_trending": float(per_source_category["trending"] or 0.0),
    }


def _rank_of(ranked: list[str], target: str) -> int | None:
    for i, item in enumerate(ranked, start=1):
        if item == target:
            return i
    return None


def category_topk_score(ranked: list[str], target_cat: str, topk: int) -> float:
    if not ranked or not target_cat:
        return 0.0
    # Imported lazily via the singleton so this helper remains stateless.
    retriever = get_retriever()
    top = ranked[:topk]
    if not top:
        return 0.0
    return sum(1 for item in top if retriever.cat_of.get(item, "") == target_cat) / len(top)


def source_cross_score(queries: dict[str, str], valid: dict[str, bool]) -> float:
    vals = [queries[k].strip().lower() for k in JSON_KEYS if valid.get(k)]
    if len(vals) < 2:
        return 0.0
    penalties = []
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            if vals[i] == vals[j]:
                penalties.append(1.0)
                continue
            a, b = set(simple_tokenize(vals[i])), set(simple_tokenize(vals[j]))
            sim = len(a & b) / max(1, len(a | b))
            penalties.append(max(0.0, (sim - 0.6) / 0.4))
    return 1.0 - float(np.mean(penalties)) if penalties else 1.0
