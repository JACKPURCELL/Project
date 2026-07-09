"""BM25 reward for MIND impression-level query GRPO."""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import bm25_scores, build_news_doc_texts, load_config, load_entity_labels, ppath, simple_tokenize  # noqa: E402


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
    raw = obj.get("query")
    ok = isinstance(raw, str)
    query = raw.strip() if ok else ""
    toks = simple_tokenize(query)
    too_long = len(toks) > int(token_cap)
    if too_long:
        query = " ".join(toks[: int(token_cap)])
    invalid = (not ok) or (not query)
    return {
        "parse_success": keys == {"query"} and not invalid,
        "partial_parse": partial,
        "missing_key_rate": 0.0 if keys == {"query"} else 1.0,
        "invalid_query": invalid,
        "avg_query_length": float(min(len(toks), int(token_cap))) if not invalid else 0.0,
        "too_long": too_long,
        "query": query,
    }


class ImpressionBM25:
    def __init__(self) -> None:
        cfg = load_config()
        nm = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"]))
        ids = nm.news_id.astype(str).tolist()
        docs = build_news_doc_texts(nm, cfg, load_entity_labels(cfg))
        self.doc_toks = {nid: simple_tokenize(doc) for nid, doc in zip(ids, docs)}
        retrieval_cfg = cfg.get("retrieval", {})
        self.k1 = float(retrieval_cfg.get("bm25_k1", 1.5))
        self.b = float(retrieval_cfg.get("bm25_b", 0.75))

    def rank(self, query: str, candidates: list[str]) -> list[str]:
        pool = [str(x) for x in candidates if str(x) in self.doc_toks]
        if not pool:
            return []
        qtok = simple_tokenize(query)
        scores = bm25_scores(qtok, [self.doc_toks[nid] for nid in pool], k1=self.k1, b=self.b)
        order = np.argsort(-np.asarray(scores, dtype=np.float32), kind="mergesort")
        return [pool[i] for i in order]


_RETRIEVER: ImpressionBM25 | None = None


def get_retriever() -> ImpressionBM25:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = ImpressionBM25()
    return _RETRIEVER


def _ndcg(ranked: list[str], targets: set[str], topk: int) -> float:
    if not targets:
        return 0.0
    dcg = 0.0
    for i, nid in enumerate(ranked[: int(topk)], start=1):
        if nid in targets:
            dcg += 1.0 / math.log2(i + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(targets), int(topk)) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def _recall(ranked: list[str], targets: set[str], topk: int) -> float:
    if not targets:
        return 0.0
    return len(set(ranked[: int(topk)]) & targets) / len(targets)


def _rank_first(ranked: list[str], targets: set[str]) -> int:
    for i, nid in enumerate(ranked, start=1):
        if nid in targets:
            return i
    return 0


GENERIC_COMPONENTS = {"news", "latest", "update", "updates", "story", "stories", "article", "articles"}


def extract_query_components(query: str, max_components: int = 8) -> list[str]:
    quoted = [m.group(1).strip() for m in re.finditer(r'"([^"]+)"', query or "")]
    parts = quoted or re.split(r"\bAND\b|\bOR\b|[;,/|()]+", query or "", flags=re.IGNORECASE)
    out, seen = [], set()
    for raw in parts:
        toks = simple_tokenize(raw)[:6]
        if not toks:
            continue
        comp = " ".join(toks)
        if comp in GENERIC_COMPONENTS or comp in seen:
            continue
        seen.add(comp)
        out.append(comp)
        if len(out) >= int(max_components):
            break
    return out


def component_reward(query: str, candidates: list[str], targets: set[str], topk: int, max_components: int) -> dict[str, float]:
    comps = extract_query_components(query, max_components=max_components)
    if not comps:
        return {"component_reward": 0.0, "component_count": 0.0, "useful_component_rate": 0.0}
    retriever = get_retriever()
    vals = [_ndcg(retriever.rank(c, candidates), targets, topk) for c in comps]
    return {
        "component_reward": float(max(vals)),
        "component_count": float(len(comps)),
        "useful_component_rate": float(sum(v > 0.0 for v in vals) / len(vals)),
    }


def _zero(parsed: dict[str, Any]) -> dict[str, float]:
    return {
        "score": 0.0,
        "retrieval_reward": 0.0,
        "format_reward": 0.0,
        "component_reward": 0.0,
        "component_count": 0.0,
        "useful_component_rate": 0.0,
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
        "ndcg@1": 0.0,
        "ndcg@5": 0.0,
        "ndcg@10": 0.0,
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | dict,
    extra_info: dict | None = None,
    topk: int = 5,
    lambda_format: float = 0.01,
    lambda_component: float = 0.0,
    query_token_cap: int = 80,
    max_components: int = 8,
    **kwargs,
) -> dict[str, float]:
    parsed = extract_answer_json(solution_str, token_cap=int(query_token_cap))
    if not parsed["parse_success"]:
        return _zero(parsed)
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    candidates = [str(x) for x in gt.get("candidate_items", [])]
    targets = set(str(x) for x in gt.get("target_items", []))
    ranked = get_retriever().rank(parsed["query"], candidates)
    retrieval_reward = _ndcg(ranked, targets, int(topk))
    format_reward = 0.5 if parsed["too_long"] else 1.0
    comp = component_reward(parsed["query"], candidates, targets, int(topk), int(max_components))
    score = retrieval_reward + float(lambda_format) * format_reward + float(lambda_component) * comp["component_reward"]
    return {
        "score": float(score),
        "retrieval_reward": float(retrieval_reward),
        "format_reward": float(format_reward),
        "component_reward": float(comp["component_reward"]),
        "component_count": float(comp["component_count"]),
        "useful_component_rate": float(comp["useful_component_rate"]),
        "rank": float(_rank_first(ranked, targets)),
        "parse_success": float(parsed["parse_success"]),
        "partial_parse_rate": float(parsed["partial_parse"]),
        "missing_key_rate": float(parsed["missing_key_rate"]),
        "invalid_query_rate": float(parsed["invalid_query"]),
        "avg_query_length": float(parsed["avg_query_length"]),
        "too_long_rate": float(parsed["too_long"]),
        "recall@1": float(_recall(ranked, targets, 1)),
        "recall@5": float(_recall(ranked, targets, 5)),
        "recall@10": float(_recall(ranked, targets, 10)),
        "ndcg@1": float(_ndcg(ranked, targets, 1)),
        "ndcg@5": float(_ndcg(ranked, targets, 5)),
        "ndcg@10": float(_ndcg(ranked, targets, 10)),
    }

