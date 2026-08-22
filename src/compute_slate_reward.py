"""Slate reward: one response carries m named guesses, the score is the target's rank in the fused list.

This is the reported metric used directly as the training signal. The label-free tables fuse the lanes
with score-normalised max and score the purchase that actually happened; so does this. A lane that
repeats another lane retrieves the same neighbourhood, adds nothing to the fused list, and therefore
costs its slot for nothing - which is the property the per-lane reward could not express and which no
inference-time rule recovered (five fusion strategies span 0.001, and rr_advance against zmax was inside
noise on twelve paired comparisons).

Reward = ndcg_weight * NDCG@k(target in fused list) + auc_weight * AUC(best lane) + format_weight * format

The AUC term is the best lane's, not the fused list's, because it exists to keep the gradient alive when
the target sits far outside the fused top-k: with one positive in a 12k pool, a slate that moved the
target from rank 9,000 to rank 900 has earned something even though NDCG@500 is still zero for both.

Diagnostics reported per row: `distinct_guesses` (the collapse measure - four lanes produced 1.82
distinct strings under the per-lane reward), `copied_seen` (guesses naming a past purchase, the
degenerate optimum of the naming SFT at 58.3%), and per-lane solo NDCG so lanes stay individually
readable.
"""
from __future__ import annotations

import html
import json
import math
import re
from typing import Any

import numpy as np

from amazon_qwen_embedding import query_input
from compute_amazon_multi_intent_reward import cache, client

INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]
TOP = 1000


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", html.unescape(str(s or "")).lower()).strip()


def parse_slate(text: str, max_words: int = 60) -> dict[str, Any]:
    """Accept the JSON object; tolerate a list or missing keys rather than scoring zero for shape alone.

    Format credit is all-or-nothing on the contract (an <answer> block with a JSON object carrying the
    four intent keys); partial parses still get retrieval credit for whatever guesses came through, so
    the gradient does not vanish while the policy is learning the shape.
    """
    raw = text or ""
    m = re.search(r"<answer>(.*?)</answer>", raw, re.S)
    blob = m.group(1) if m else raw
    ok_block = bool(m)
    obj = None
    m2 = re.search(r"\{.*\}", blob, re.S)
    if m2:
        try:
            obj = json.loads(m2.group(0))
        except Exception:  # noqa: BLE001
            obj = {k: v for k, v in re.findall(r'"([a-z_]+)"\s*:\s*"(.*?)"', m2.group(0), re.S)}
    if obj is None:
        m3 = re.search(r"\[.*\]", blob, re.S)
        if m3:
            try:
                lst = json.loads(m3.group(0))
                obj = {INTENTS[i]: v for i, v in enumerate(lst) if i < len(INTENTS)}
            except Exception:  # noqa: BLE001
                obj = None
    guesses: dict[str, str] = {}
    if isinstance(obj, dict):
        for k in INTENTS:
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                guesses[k] = " ".join(v.split()[:max_words])
    return {"guesses": guesses,
            "format_reward": float(ok_block and len(guesses) == len(INTENTS)),
            "valid": bool(guesses),
            "n_guesses": float(len(guesses)),
            "length": float(sum(len(v.split()) for v in guesses.values()))}


def _fused_rank(lists: list[tuple[np.ndarray, np.ndarray]], target: int) -> int:
    acc: dict[int, float] = {}
    for ids, sc in lists:
        mu, sd = float(sc.mean()), float(sc.std()) or 1e-6
        z = (sc - mu) / sd
        for x, v in zip(ids.tolist(), z.tolist()):
            if v > acc.get(x, -1e9):
                acc[x] = v
    if target not in acc:
        return 0
    return 1 + sum(1 for v in acc.values() if v > acc[target])


def score_one(
    solution_str: str,
    ground_truth: str | dict,
    *,
    rank_topk: int = 500,
    max_query_words: int = 60,
    ndcg_weight: float = 0.6,
    auc_weight: float = 0.4,
    format_weight: float = 0.02,
    **kwargs: Any,
) -> dict[str, float]:
    p = parse_slate(solution_str, max_query_words)
    out = {"score": 0.0, "retrieval_reward": 0.0, "auc_reward": 0.0,
           "format_reward": p["format_reward"], "parse_success": float(p["valid"]),
           "n_guesses": p["n_guesses"], "distinct_guesses": 0.0, "copied_seen": 0.0,
           "target_rank": 0.0, "avg_query_length": p["length"],
           "resp_words": float(len((solution_str or "").split()))}
    for k in (10, 50, 100, 500, 2000):
        out[f"recall@{k}"] = 0.0
    if not p["valid"]:
        return out

    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    item_cache = cache()
    ti = item_cache.target_index(str(gt.get("target_item", "")))
    if ti is None:
        return out
    seen_titles = {_norm(t) for t in (gt.get("seen_titles") or [])}
    keys = [k for k in INTENTS if k in p["guesses"]]
    texts = [p["guesses"][k] for k in keys]
    out["distinct_guesses"] = float(len({_norm(t) for t in texts}))
    out["copied_seen"] = float(sum(1 for t in texts if _norm(t) in seen_titles))

    vecs = np.asarray(client().embed([query_input(t) for t in texts]), dtype=np.float32)
    E = np.asarray(item_cache.embeddings, dtype=np.float32)
    lists, best_rank = [], None
    n_pool = E.shape[0]
    for j in range(len(texts)):
        s = E @ vecs[j]
        part = np.argpartition(-s, TOP)[:TOP]
        o = part[np.argsort(-s[part])]
        lists.append((o.astype(np.int64), s[o].astype(np.float32)))
        r = 1 + int(np.count_nonzero(s > float(s[ti])))
        best_rank = r if best_rank is None else min(best_rank, r)
        out[f"ndcg_{keys[j]}"] = (1.0 / math.log2(r + 1)) if r <= int(rank_topk) else 0.0

    rank = _fused_rank(lists, ti)
    ndcg = 1.0 / math.log2(rank + 1) if rank and rank <= int(rank_topk) else 0.0
    auc = 1.0 - (best_rank - 1) / (n_pool - 1) if n_pool > 1 else 0.0
    out.update({
        "score": float(float(ndcg_weight) * ndcg + float(auc_weight) * auc
                       + float(format_weight) * p["format_reward"]),
        "retrieval_reward": float(ndcg), "auc_reward": float(auc),
        "target_rank": float(rank if rank else n_pool),
    })
    for k in (10, 50, 100, 500, 2000):
        out[f"recall@{k}"] = float(bool(rank) and rank <= k)
    return out


def compute_score_single(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score_one(solution_str, ground_truth, **kwargs)


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs):
    return [score_one(s, g, **kwargs) for s, g in zip(solution_strs, ground_truths)]
