"""Custom reward for MIND direct-GRPO joint JSON responses."""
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
from mind_direct_rl_prompt import JSON_KEYS  # noqa: E402
from sft_common import (  # noqa: E402
    bm25_scores,
    build_news_doc_texts,
    load_config,
    load_entity_labels,
    load_news_lookups,
    ppath,
    simple_tokenize,
)
from eval_llm_queries import BGE  # noqa: E402

KEY_TO_SOURCE = {
    "Personalized": "personalized",
    "Exploratory": "exploratory",
    "Trending": "trending",
    "Zeitgeist": "zeitgeist",
}


def extract_answer_json(text: str, token_cap: int = 80) -> dict[str, Any]:
    """Parse <answer>{flat JSON}</answer> and return queries plus parser metrics."""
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

    missing = [k for k in JSON_KEYS if k not in obj]
    extra = [k for k in obj if k not in set(JSON_KEYS)]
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


class FrozenRetriever:
    def __init__(self, cfg: dict, backend: str):
        self.cfg = cfg
        self.backend = backend
        rf = cfg["recall_filter"]
        self.retrieval_cfg = cfg.get("retrieval", {})
        nm = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"]))
        self.ids = nm.news_id.tolist()
        self.id2row = {n: i for i, n in enumerate(self.ids)}
        self.docs = build_news_doc_texts(nm, cfg, load_entity_labels(cfg))
        self.doc_toks = {n: simple_tokenize(self.docs[i]) for i, n in enumerate(self.ids)}
        self.emb = None
        self.enc = None
        if backend in {"bge", "hybrid"}:
            cache_dir = ppath(cfg["paths"]["processed_dir"]) / "cache"
            emb_path = cache_dir / self.retrieval_cfg.get("bge_doc_cache", "bge_news_meta_emb.npy")
            self.enc = BGE(rf["retriever_model"], rf["bge_query_prefix"], int(rf["encode_batch_size"]))
            if emb_path.exists() and np.load(emb_path, mmap_mode="r").shape[0] == len(self.ids):
                self.emb = np.load(emb_path)
            else:
                self.emb = self.enc.enc(self.docs, is_query=False)
                cache_dir.mkdir(parents=True, exist_ok=True)
                np.save(emb_path, self.emb)

    def rank(self, query: str, pool: list[str]) -> list[str]:
        pool = [p for p in pool if p in self.id2row]
        if not pool:
            return []
        score = np.zeros(len(pool), dtype=np.float32)
        if self.backend in {"bge", "hybrid"}:
            qe = self.enc.enc([query], is_query=True)[0]
            prow = [self.id2row[p] for p in pool]
            score += float(self.retrieval_cfg.get("bge_weight", 0.5)) * _norm(self.emb[prow] @ qe)
        if self.backend in {"bm25", "hybrid"}:
            bm = bm25_scores(
                simple_tokenize(query),
                [self.doc_toks[p] for p in pool],
                k1=float(self.retrieval_cfg.get("bm25_k1", 1.5)),
                b=float(self.retrieval_cfg.get("bm25_b", 0.75)),
            )
            score += float(self.retrieval_cfg.get("bm25_weight", 0.5)) * _norm(np.asarray(bm, dtype=np.float32))
        return [pool[i] for i in np.argsort(-score)]


def _norm(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo)


_CFG = None
_RETRIEVER = None


def get_retriever(backend: str) -> FrozenRetriever:
    global _CFG, _RETRIEVER
    if _CFG is None:
        _CFG = load_config()
    if _RETRIEVER is None or _RETRIEVER.backend != backend:
        _RETRIEVER = FrozenRetriever(_CFG, backend)
    return _RETRIEVER


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | dict,
    extra_info: dict | None = None,
    retrieval_backend: str | None = None,
    retrieval_metric: str = "ndcg",
    topk: int = 5,
    lambda_format: float = 0.1,
    lambda_cross: float = 0.1,
    query_token_cap: int = 80,
    **kwargs,
) -> dict[str, float]:
    cfg = load_config()
    backend = retrieval_backend or cfg.get("grpo", {}).get("retrieval_backend") or cfg.get("retrieval", {}).get("backend", "hybrid")
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    parsed = extract_answer_json(solution_str, token_cap=int(query_token_cap))
    retriever = get_retriever(backend)

    per_source_recall: dict[str, float | None] = {}
    per_source_ndcg: dict[str, float | None] = {}
    applicable_scores = []
    hit_union = set()
    all_targets = []
    retrieval_metric = (retrieval_metric or "ndcg").lower()
    if retrieval_metric not in {"ndcg", "recall"}:
        retrieval_metric = "ndcg"
    for key in JSON_KEYS:
        src = KEY_TO_SOURCE[key]
        targets = list(gt.get("source_targets", {}).get(src, []) or [])
        all_targets.extend(targets)
        if not targets:
            per_source_recall[src] = None
            per_source_ndcg[src] = None
            continue
        if not parsed["valid"][key]:
            per_source_recall[src] = 0.0
            per_source_ndcg[src] = 0.0
            applicable_scores.append(0.0)
            continue
        q = parsed["queries"][key]
        hits = 0
        ndcg_sum = 0.0
        for t in targets:
            pool = gt.get("pool_by_target", {}).get(t, [])
            ranked = retriever.rank(q, pool)
            rank = _rank_of(ranked, t)
            ok = rank is not None and rank <= topk
            hits += int(ok)
            if ok:
                hit_union.add(t)
                ndcg_sum += 1.0 / math.log2(rank + 1)
        recall = hits / max(1, len(targets))
        ndcg = ndcg_sum / max(1, len(targets))
        per_source_recall[src] = recall
        per_source_ndcg[src] = ndcg
        applicable_scores.append(ndcg if retrieval_metric == "ndcg" else recall)

    retrieval_reward = float(np.mean(applicable_scores)) if applicable_scores else 0.0
    format_rate = 1.0 - float(parsed["invalid_source_rate"])
    if parsed["too_long_rate"] > 0:
        format_rate *= max(0.0, 1.0 - float(parsed["too_long_rate"]))
    cross_score = source_cross_score(parsed["queries"], parsed["valid"])
    aggregate_union_recall = len(hit_union) / max(1, len(set(all_targets)))
    score = retrieval_reward + float(lambda_format) * format_rate + float(lambda_cross) * cross_score

    return {
        "score": float(score),
        "retrieval_reward": retrieval_reward,
        "retrieval_ndcg": float(np.mean([v for v in per_source_ndcg.values() if v is not None])) if any(v is not None for v in per_source_ndcg.values()) else 0.0,
        "format_reward": format_rate,
        "cross_reward": cross_score,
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
        "recall_zeitgeist": float(per_source_recall["zeitgeist"] or 0.0),
        "ndcg_personalized": float(per_source_ndcg["personalized"] or 0.0),
        "ndcg_exploratory": float(per_source_ndcg["exploratory"] or 0.0),
        "ndcg_trending": float(per_source_ndcg["trending"] or 0.0),
        "ndcg_zeitgeist": float(per_source_ndcg["zeitgeist"] or 0.0),
    }


def _rank_of(ranked: list[str], target: str) -> int | None:
    for i, item in enumerate(ranked, start=1):
        if item == target:
            return i
    return None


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
