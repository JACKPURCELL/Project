"""Group reward for the point-at pipeline: each lane is paid its marginal contribution to the fused list.

Why the per-row reward cannot work here, measured rather than argued. Under the standard reward each
lane independently maximises the target's rank for its own query, and copying a title out of the
history is a good way to do that: on this data the next purchase shares the previous one's brand 14.8%
of the time and its fine category 17.5%, which is the same effect that puts Last Item Search at 0.0420
Recall@5, above our trained descriptive pipeline's 0.0371. So the naming policy's copying was not a
training failure, it was the objective being satisfied: the SFT policy copied on 58.3% of generations,
and over GRPO's first 44 steps the rate went up, not down, oscillating around 0.65 to 0.81. Masking the
shopper's own items in the reward does not fix it either - it removes about ten items from a
12,094-item pool, and a copied query's target rank barely moves (329 against 327, score 0.4809 against
0.4810). The failure is not that copying scores well, it is that all m lanes discover the same trick and
the slate collapses: four lanes produced 1.82 distinct strings.

What this changes. The unit of credit becomes the slate. For lane i's rollout k the NDCG term is

    marginal(i, k) = mean over the other lanes' rollouts j of
                     [ NDCG_fused(lane i's query k together with the others' queries j)
                       - NDCG_fused(the others' queries j alone) ]

A lane that repeats what another lane already retrieves adds nothing and earns nothing on this term; a
lane that reaches a region no other lane reached is paid for exactly that. Averaging over the other
lanes' rollouts is what keeps the credit attributable: without it, lane i's advantage across its own n
rollouts would be dominated by which rollouts the other lanes happened to draw.

The AUC term stays per-lane and unchanged, because it is the dense signal that keeps a rollout whose
target sits far outside the fused top-k from having a flat gradient - the same reason the published
reward carries it.

Layout requirements, asserted rather than assumed. verl repeats each prompt `rollout_n` times
consecutively (`DataProto.repeat(interleave=True)`) and the launcher sets `data.shuffle=False`, so rows
arrive as [p0r0..p0r(n-1), p1r0..p1r(n-1), ...] in dataset order. The dataset must therefore be sorted
so one shopper's lanes are adjacent prompts. Both facts are checked at runtime: rows within a prompt
group must share a ground truth, and the fraction of shoppers whose lanes actually co-occur in the
batch is reported as `group_lanes`. If that number is near 1 the reward is a genuine slate reward; if it
collapses to 1 lane per group this degenerates to the per-row reward and says so.

Entry point: `compute_score_batch`, used with `reward.reward_manager.name=batch`.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any

import numpy as np

from compute_amazon_multi_intent_reward import _zero, cache, client, parse_answer, response_penalty
from amazon_qwen_embedding import query_input

TOP = 1000


def _fuse_ndcg(lists: list[tuple[np.ndarray, np.ndarray]], target: int, rank_topk: int) -> float:
    """Score-normalised max fusion, then the target's NDCG in the fused ranking.

    zmax is the strategy the label-free tables fix across every dataset, so the reward optimises the
    quantity that gets reported rather than a proxy for it.
    """
    if not lists:
        return 0.0
    acc: dict[int, float] = {}
    for ids, sc in lists:
        mu, sd = float(sc.mean()), float(sc.std()) or 1e-6
        z = (sc - mu) / sd
        for x, v in zip(ids.tolist(), z.tolist()):
            if v > acc.get(x, -1e9):
                acc[x] = v
    if target not in acc:
        return 0.0
    better = sum(1 for v in acc.values() if v > acc[target])
    rank = better + 1
    return 1.0 / math.log2(rank + 1) if rank <= int(rank_topk) else 0.0


def compute_score_batch(
    data_sources,
    solution_strs,
    ground_truths,
    extra_infos=None,
    *,
    rollout_n: int = 4,
    rank_topk: int = 500,
    max_query_tokens: int = 220,
    ndcg_weight: float = 0.6,
    auc_weight: float = 0.4,
    format_weight: float = 0.02,
    resp_penalty_weight: float = 0.0,
    resp_penalty_start: int = 120,
    resp_penalty_full: int = 300,
    **kwargs: Any,
) -> list[dict[str, float]]:
    n_rows = len(solution_strs)
    out: list[dict[str, float]] = []
    parsed_all = []
    for s in solution_strs:
        p = parse_answer(s, max_query_tokens)
        parsed_all.append(p)
        o = _zero(p)
        o["resp_penalty"] = response_penalty(s, resp_penalty_weight, resp_penalty_start,
                                             resp_penalty_full)
        o["resp_words"] = float(len((s or "").split()))
        out.append(o)

    gts = [json.loads(g) if isinstance(g, str) else g for g in ground_truths]
    item_cache = cache()

    # Prompt groups: rollout_n consecutive rows share a prompt. Verify rather than trust.
    n_prompts = n_rows // max(1, int(rollout_n))
    layout_ok = n_rows % max(1, int(rollout_n)) == 0
    if layout_ok:
        for p in range(n_prompts):
            base = gts[p * rollout_n]
            for k in range(1, rollout_n):
                g = gts[p * rollout_n + k]
                if (str(g.get("user_id")) != str(base.get("user_id"))
                        or str(g.get("intent")) != str(base.get("intent"))):
                    layout_ok = False
                    break
            if not layout_ok:
                break
    if not layout_ok:
        print("[group reward] unexpected row layout; falling back to per-lane NDCG", flush=True)

    # Embed and rank every valid query once.
    live = [i for i in range(n_rows) if parsed_all[i]["valid"]]
    lists: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if live:
        cli = client()
        vecs = []
        for b in range(0, len(live), 128):
            vecs.append(np.asarray(cli.embed([query_input(parsed_all[i]["query"])
                                              for i in live[b:b + 128]]), dtype=np.float32))
        Q = np.concatenate(vecs)
        E = np.asarray(item_cache.embeddings, dtype=np.float32)
        for j, i in enumerate(live):
            s = E @ Q[j]
            part = np.argpartition(-s, TOP)[:TOP]
            o = part[np.argsort(-s[part])]
            lists[i] = (o.astype(np.int64), s[o].astype(np.float32))

    # Shoppers whose lanes co-occur in this batch: prompt -> user, grouped.
    by_user: dict[str, list[int]] = defaultdict(list)
    if layout_ok:
        for p in range(n_prompts):
            by_user[str(gts[p * rollout_n].get("user_id"))].append(p)
    lanes_per_group = [len(v) for v in by_user.values()] or [1]

    for i in range(n_rows):
        o = out[i]
        p = parsed_all[i]
        if not p["valid"]:
            o["score"] = -float(resp_penalty_weight) * o["resp_penalty"]
            continue
        gt = gts[i]
        intent = str(gt.get("intent", ""))
        ti = item_cache.target_index(str(gt.get("target_item", "")))
        if ti is None or i not in lists:
            continue
        ids, sc = lists[i]
        hit = np.where(ids == ti)[0]
        solo_rank = int(hit[0]) + 1 if hit.size else TOP + 1
        n_pool = int(np.asarray(item_cache.embeddings).shape[0])
        # AUC needs the true rank against the whole pool, not the truncated dump.
        full_rank = solo_rank
        if not hit.size:
            s_full = np.asarray(item_cache.embeddings, dtype=np.float32) @ \
                np.asarray(client().embed([query_input(p["query"])])[0], dtype=np.float32)
            full_rank = 1 + int(np.count_nonzero(s_full > float(s_full[ti])))
        auc = 1.0 - (full_rank - 1) / (n_pool - 1) if n_pool > 1 else 0.0
        solo_ndcg = 1.0 / math.log2(solo_rank + 1) if solo_rank <= int(rank_topk) else 0.0

        marginal = solo_ndcg
        n_lanes = 1
        if layout_ok:
            prompt_i = i // rollout_n
            k = i % rollout_n
            peers = [q for q in by_user[str(gt.get("user_id"))] if q != prompt_i]
            n_lanes = len(peers) + 1
            if peers:
                gains = []
                for j in range(int(rollout_n)):
                    others = [lists[q * rollout_n + j] for q in peers
                              if (q * rollout_n + j) in lists]
                    with_me = _fuse_ndcg(others + [lists[i]], ti, rank_topk)
                    without = _fuse_ndcg(others, ti, rank_topk)
                    gains.append(with_me - without)
                marginal = float(np.mean(gains)) if gains else solo_ndcg
        o.update({
            "score": float(float(ndcg_weight) * marginal + float(auc_weight) * auc
                           + float(format_weight) * p["format_reward"]
                           - float(resp_penalty_weight) * o["resp_penalty"]),
            "retrieval_reward": float(solo_ndcg),
            "marginal_ndcg": float(marginal),
            "auc_reward": float(auc),
            "format_reward": float(p["format_reward"]),
            "parse_success": 1.0,
            "target_rank": float(full_rank),
            "avg_query_length": float(p["length"]),
            "too_long_rate": float(p["too_long"]),
            "group_lanes": float(n_lanes),
        })
        for kk in (10, 50, 100, 500, 2000):
            o[f"recall@{kk}"] = float(full_rank <= kk)
        if intent:
            o[f"ndcg_{intent}"] = float(solo_ndcg)
    return out


def compute_score_single(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """Validation path: verl scores the validation set row by row, where no slate exists. Falls back to
    the per-lane NDCG so the validation curve stays comparable with every other run."""
    from compute_amazon_multi_intent_reward import score_one
    return score_one(solution_str, ground_truth, **{k: v for k, v in kwargs.items()
                                                    if k != "rollout_n"})
