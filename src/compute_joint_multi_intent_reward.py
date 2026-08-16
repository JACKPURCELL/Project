"""Multi-intent reward for a policy trained on SEVERAL categories at once.

Joint training mixes rows whose targets live in different retrieval indices, but the published
reward resolves its catalogue from one process-wide environment variable. Left alone, every row
from a category other than the one that loaded first would come back `target_index is None` and
earn a flat zero — a silent failure that looks like a hard task rather than a bug.

This module does **not** reimplement the scoring. It imports the published `score_one` and swaps
only its `cache()` lookup for one that routes on `ground_truth["catalog"]`, so the reward function
the joint run optimises is byte-identical to the one every single-category run used. Anything else
would make joint-vs-single a comparison of two reward functions.

Caches are per prefix and memory-mapped, so workers share one copy of each index through the page
cache instead of each paying ~450 MB per category. A row with no `catalog` field falls through to
the environment variable, so this file also runs a single-category setup unchanged.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from amazon_qwen_embedding import ProductEmbeddingCache

import compute_amazon_multi_intent_reward as PUBLISHED

ROOT = Path("/home/ubuntu/Project")

# Prefix -> embedding cache directory. "amazon" is Beauty, keeping the name the published
# artefacts already use.
CATALOGS = {
    "amazon": ROOT / "data/processed/amazon_qwen3_embedding_4b",
    "vg": ROOT / "data/processed/vg_qwen3_embedding_4b",
    "cl": ROOT / "data/processed/cl_qwen3_embedding_4b",
    "sp": ROOT / "data/processed/sp_qwen3_embedding_4b",
    "st": ROOT / "data/processed/st_qwen3_embedding_4b",
}

_CACHES: dict[str, ProductEmbeddingCache] = {}
_LOCK = threading.Lock()
_CURRENT = threading.local()


def cache_for(name: str) -> ProductEmbeddingCache:
    key = name if name in CATALOGS else "__env__"
    with _LOCK:
        if key not in _CACHES:
            _CACHES[key] = (ProductEmbeddingCache(str(CATALOGS[name])) if key != "__env__"
                            else ProductEmbeddingCache())
        return _CACHES[key]


def _routed_cache() -> ProductEmbeddingCache:
    """Stands in for the published module's `cache()`, which takes no arguments.

    The catalogue for the row being scored is stashed on thread-local state by `score_one` just
    before delegating; thread-local rather than a plain global because a reward worker may score
    several rows concurrently.
    """
    return cache_for(getattr(_CURRENT, "catalog", ""))


PUBLISHED.cache = _routed_cache


def score_one(solution_str: str, ground_truth: str | dict, **kwargs: Any) -> dict[str, float]:
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    _CURRENT.catalog = str(gt.get("catalog", ""))
    return PUBLISHED.score_one(solution_str, ground_truth, **kwargs)


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


# The launcher asks for this name specifically (`custom_reward_function.name=compute_score_single`),
# so it has to exist here too — the published module exports all three entry points.
def compute_score_single(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    return [score_one(s, g, **kwargs) for s, g in zip(solution_strs, ground_truths)]
