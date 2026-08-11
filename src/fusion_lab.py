"""Retrieval-side levers for the intents where generation barely helps.

Scope discipline: the generation prompts are frozen (they are the midterm checkpoint) and nothing here
trains anything. Every lever below acts *after* the policy has written its query, so it composes with
the existing checkpoints instead of replacing them.

The weak intents share a shape. Where generation barely beats — or loses to — the no-generation
signal, the generated query is not adding information so much as *displacing* it:

  ESCI Exact        raw search query 0.5272  vs  ours 0.5287   (tie; the shopper's words are already good)
  ESCI Substitute   raw search query 0.1463  vs  ours 0.1455   (tie)
  MIND Personalized base zero-shot   0.4220  vs  ours 0.4040   (training makes it worse)

In all three the discarded signal is still available for free at inference: the raw query, or the
click history. So the lever is to stop choosing between them and score against both.

`sweep_fusion` evaluates, for one intent at a time:
  * alpha blend  — s = a*sim_gen + (1-a)*sim_aux, over normalized embeddings (cosine), a in [0,1]
  * RRF          — rank-based fusion, scale-free, for when the two similarity distributions differ
  * max-pool     — s = max(sim_gen, sim_aux), the "either signal may fire" variant

a=1 recovers the current system and a=0 recovers the no-generation baseline, so both endpoints are
present in every sweep and the table is self-checking: if the endpoints do not reproduce the known
numbers, the harness is wrong, not the finding.
"""
from __future__ import annotations

import math

import numpy as np


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def ndcg_multi(ranks: np.ndarray, n_pos: int, k: int) -> float:
    """Binary-relevance NDCG@k for a row with several positives (ESCI)."""
    hits = ranks[ranks <= k]
    if hits.size == 0:
        return 0.0
    dcg = float(np.sum(1.0 / np.log2(hits + 1.0)))
    ideal = sum(1.0 / math.log2(i + 2.0) for i in range(min(n_pos, k)))
    return dcg / ideal if ideal > 0 else 0.0


def ndcg_single(rank: int, k: int) -> float:
    """NDCG@k for a row with exactly one positive (MIND next-1, Amazon leave-one-out)."""
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0


def ranks_of(scores: np.ndarray, pos_rows: np.ndarray) -> np.ndarray:
    """1-based ranks of the positives under `scores` (higher is better), pessimistic on ties.

    rank = #(strictly greater) + #(equal, including the item itself), i.e. the worst position the
    item could occupy among its ties. With no ties this is exactly `1 + #greater`, so tie-free rows
    are scored identically to the eval scripts.

    Handling ties pessimistically is not a detail here. A row whose generation failed to parse has an
    all-zero similarity vector; under a strict `>` comparison every positive ties at rank 1 and the
    row scores NDCG 1.4 instead of 0 (the DCG sums several rank-1 hits while the ideal assumes ranks
    1,2,3...). That silently inflated pure-generation ESCI Exact from 0.397 to 0.462 — larger than any
    effect being measured. Pessimistic ranking sends those rows to rank N, i.e. 0, which is what the
    protocol does with an unparseable generation.
    """
    pos = scores[pos_rows]
    greater = np.count_nonzero(scores[None, :] > pos[:, None], axis=1)
    equal = np.count_nonzero(scores[None, :] == pos[:, None], axis=1)
    return np.sort(greater + equal)


def rrf_scores(sim_a: np.ndarray, sim_b: np.ndarray, k: float = 60.0) -> np.ndarray:
    """Reciprocal-rank fusion of two similarity vectors over the same item set.

    Scale-free: only the orderings matter. That is the point — a generated description and a
    three-word search query produce cosine distributions that are not on a comparable scale, so a
    linear blend of their raw similarities is partly just a comparison of their variances.
    """
    out = np.zeros_like(sim_a, dtype=np.float32)
    for s in (sim_a, sim_b):
        order = np.argsort(-s, kind="mergesort")
        rr = np.empty(len(s), dtype=np.float32)
        rr[order] = 1.0 / (k + 1.0 + np.arange(len(s), dtype=np.float32))
        out += rr
    return out


ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def sweep_fusion(rows, k: int = 10, alphas=ALPHAS) -> dict:
    """Score one intent under every fusion variant.

    `rows` yields dicts with:
      sim_gen, sim_aux : (n_items,) similarity of the generated query / auxiliary signal
      pos              : indices of the positives within that item set
    Returns {variant_name: mean NDCG@k}. Every row is counted in every variant, so the means are
    directly comparable across variants and against the protocol number.
    """
    return {name: (float(np.mean(v)) if v else float("nan"))
            for name, v in sweep_fusion_rows(rows, k, alphas).items()}


def sweep_fusion_rows(rows, k: int = 10, alphas=ALPHAS) -> dict:
    """Same sweep, but keeps the per-row scores so a variant can be *chosen* on one fold and
    *measured* on another. Reporting max-over-alpha on the same rows that chose it is selection on
    the test set and overstates the gain; `holdout_gain` below uses these to avoid that."""
    acc = {f"alpha={a:.1f}": [] for a in alphas}
    acc["rrf"] = []
    acc["max"] = []
    for r in rows:
        g, x, pos = r["sim_gen"], r["sim_aux"], np.asarray(r["pos"])
        n_pos = int(pos.size)
        if n_pos == 0:
            continue
        scorer = ndcg_multi if n_pos > 1 else (lambda rk, npos, kk: ndcg_single(int(rk[0]), kk))
        for a in alphas:
            s = a * g + (1.0 - a) * x
            acc[f"alpha={a:.1f}"].append(scorer(ranks_of(s, pos), n_pos, k))
        acc["rrf"].append(scorer(ranks_of(rrf_scores(g, x), pos), n_pos, k))
        acc["max"].append(scorer(ranks_of(np.maximum(g, x), pos), n_pos, k))
    return acc


def holdout_gain(rows, k: int = 10, alphas=ALPHAS, folds: int = 2) -> dict:
    """Two-fold honest estimate of what fusion buys.

    On each fold: choose the best variant using the OTHER fold only, then score this fold with it.
    Averaged over folds, so no row contributes to both choosing and measuring. Reported next to
    `alpha=1.0` (generation alone) and `alpha=0.0` (auxiliary alone), which need no tuning and so are
    unaffected by the distinction.

    Rows are split by position, which is arbitrary but fixed — the sample itself was already drawn
    with a fixed seed upstream.
    """
    per = sweep_fusion_rows(rows, k, alphas)
    names = list(per)
    n = len(next(iter(per.values()), []))
    if n < 2 * folds:
        return dict(holdout=float("nan"), picked=[], n=n)
    idx = np.arange(n)
    parts = [idx[i::folds] for i in range(folds)]
    scores, picked = [], []
    for f in range(folds):
        test = parts[f]
        train = np.concatenate([parts[j] for j in range(folds) if j != f])
        best = max(names, key=lambda nm: float(np.mean(np.asarray(per[nm])[train])))
        picked.append(best)
        scores.append(float(np.mean(np.asarray(per[best])[test])))
    return dict(holdout=float(np.mean(scores)), picked=picked, n=n)


def render(title: str, per_intent: dict, baseline_note: str = "") -> list[str]:
    """Markdown table: one row per intent, one column per fusion variant."""
    intents = list(per_intent)
    variants = list(next(iter(per_intent.values())))
    lines = [f"### {title}", ""]
    if baseline_note:
        lines += [baseline_note, ""]
    lines += ["| intent | " + " | ".join(variants) + " | best |",
              "|---" * (len(variants) + 2) + "|"]
    for it in intents:
        vals = per_intent[it]
        best = max(vals, key=lambda n: (vals[n] if vals[n] == vals[n] else -1))
        lines.append(f"| {it} | " + " | ".join(f"{vals[v]:.4f}" for v in variants)
                     + f" | **{best} {vals[best]:.4f}** |")
    macro = {v: float(np.mean([per_intent[it][v] for it in intents])) for v in variants}
    bm = max(macro, key=lambda n: macro[n])
    lines.append("| **MACRO** | " + " | ".join(f"{macro[v]:.4f}" for v in variants)
                 + f" | **{bm} {macro[bm]:.4f}** |")
    lines.append("")
    return lines
