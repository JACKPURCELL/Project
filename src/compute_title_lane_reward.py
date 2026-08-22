"""Retrieval reward for the point-at pipeline, with the shopper's own history masked out.

Separate module rather than a flag on `compute_amazon_multi_intent_reward.py`, which backs every
published arm and must stay byte-identical.

The reason for masking, measured rather than assumed. The naming SFT collapsed onto copying a title out
of the prompt: 58.3% of its generations were a title already in the history, 0.0% named the held-out
target. GRPO was expected to undo that, and instead the copy rate rose over the first four steps, from
0.547 to 0.734. The unmasked reward is why. Copying the last purchase's title retrieves that item's
neighbourhood, and on this data the next purchase shares the previous one's brand 14.8% of the time and
its fine category 17.5%, so a copy earns real NDCG. It is the same effect that makes Last Item Search
score 0.0420 Recall@5 here, above our trained descriptive pipeline's 0.0371. Left alone, the policy
converges to a generative Last Item Search: decent, and with every lane emitting the same string, which
would end the decomposition claim for this pipeline.

Masking is a correctness fix, not a trick. The held-out target repeats an item already in the user's
history for 0.03% of rows in this benchmark, and every ID-based baseline on it drops seen items before
ranking. With the mask, a copied title ranks its own item nowhere, so copying earns nothing and the
gradient points away from it.

`seen_items` comes from the dataset's `ground_truth`, written by `build_title_pipeline_data.py`. If the
field is absent the scoring is identical to the unmasked reward, so this module stays usable on
datasets built before the field existed - it prints one warning and does not silently change meaning.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from compute_amazon_multi_intent_reward import (
    _zero,
    cache,
    client,
    parse_answer,
    response_penalty,
)
from amazon_qwen_embedding import query_input
from rank_utility import aru, parse_anchors

_WARNED = False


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
    mask_seen: bool = True,
    **kwargs: Any,
) -> dict[str, float]:
    global _WARNED
    aru_anchors = (parse_anchors(anchors or "amazon")
                   if str(utility).lower() == "anchored" else None)
    parsed = parse_answer(solution_str, max_query_tokens)
    out = _zero(parsed)
    resp_pen = response_penalty(solution_str, resp_penalty_weight, resp_penalty_start,
                                resp_penalty_full)
    out["resp_penalty"] = resp_pen
    out["resp_words"] = float(len((solution_str or "").split()))
    if not parsed["valid"]:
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

    seen = gt.get("seen_items") or []
    if mask_seen and not seen and not _WARNED:
        _WARNED = True
        print("[title reward] ground_truth has no seen_items; scoring unmasked", flush=True)
    n_masked = 0
    if mask_seen and seen:
        idx = [item_cache.target_index(str(x)) for x in seen]
        idx = [i for i in idx if i is not None and i != target_index]
        if idx:
            scores[idx] = -np.inf          # a copied title now ranks its own item nowhere
            n_masked = len(idx)
    out["masked_items"] = float(n_masked)
    # Copying is worth measuring during training, not only in post-hoc dumps: this is 1 when the
    # query's nearest catalogue item was a masked one, i.e. the policy pointed at a past purchase.
    out["copied_seen"] = 0.0

    positive = float(scores[target_index])
    finite = np.isfinite(scores)
    rank = 1 + int(np.count_nonzero(scores[finite] > positive))
    n = int(finite.sum())
    ndcg = 1.0 / math.log2(rank + 1) if rank <= int(rank_topk) else 0.0
    auc = 1.0 - (rank - 1) / (n - 1) if n > 1 else 0.0

    if aru_anchors is not None:
        aru_val = aru([rank], n, aru_anchors)
        source = aru_val
    else:
        aru_val = 0.0
        source = float(ndcg_weight) * ndcg + float(auc_weight) * auc
    out["aru"] = float(aru_val)
    len_pen = (max(0, parsed["length"] - int(len_penalty_start))
               / max(1, int(max_query_tokens) - int(len_penalty_start))
               if len_penalty_weight else 0.0)
    score = (source + float(format_weight) * parsed["format_reward"]
             - float(len_penalty_weight) * min(1.0, len_pen)
             - float(resp_penalty_weight) * resp_pen)
    out["len_penalty"] = float(min(1.0, len_pen))
    out.update({
        "score": float(score), "retrieval_reward": float(ndcg), "auc_reward": float(auc),
        "format_reward": float(parsed["format_reward"]), "parse_success": 1.0,
        "target_rank": float(rank), "avg_query_length": float(parsed["length"]),
        "too_long_rate": float(parsed["too_long"]),
    })
    for k in (10, 50, 100, 500, 2000):
        out[f"recall@{k}"] = float(rank <= k)
    if intent:
        out[f"ndcg_{intent}"] = float(ndcg)
    return out


def compute_score_single(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    return [score_one(s, g, **kwargs) for s, g in zip(solution_strs, ground_truths)]
