"""Every number the main-text tables need once best-of-2 becomes the reported \\sys row.

Three blocks, one per table:

* Table 2/3 (oracle-routed): per-intent, MACRO and nat.-freq NDCG for greedy, sampled and
  best-of-2, plus the paired bootstrap of best-of-2 against the trained single-query arm. The metric
  is `common.metrics_from_ranks` over the gold lane only, which is the call `dump_artifacts` makes
  and which reproduces the published greedy row exactly.
* Table 4 (label-free): the same three arms under RRF k=60 with nothing routed by a label, against
  the matched single-query arm and the no-generation floor.

Selection reads the held-out target in every case, so best-of-2 is an oracle ceiling on a second
sample rather than a servable protocol; the caller is expected to say so.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

import common as C          # noqa: E402
import fusion as F          # noqa: E402

BOOT = 10_000
TOP = 1000
FUSION = "rrf60"            # the one strategy Table 4 fixes across tasks


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def paired(d: np.ndarray) -> tuple[float, float, float, float]:
    """(delta, lo, hi, p) from a paired bootstrap over the per-row differences."""
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, d.size, size=(BOOT, d.size))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), float(2 * min((bs <= 0).mean(), (bs >= 0).mean()))


# ---------------------------------------------------------------- oracle-routed (Tables 2 and 3)

def gold_lane(stem: str) -> dict:
    out = {}
    for line in open(ROOT / f"results/rebuttal/raw/{stem}.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["intent"] not in ("single", r["gold_intent"]) or r["n_target_in_catalog"] == 0:
            continue
        out[(r["row_id"], r["gold_intent"])] = (np.asarray(r["target_global_ranks"]), len(r["target_ids"]))
    return out


def nat_weights(task: str) -> dict:
    nat = C.TASKS[task]["nat_freq"]
    if nat:
        return nat
    # MIND weights by the intent frequencies of its own test split, as the published column does
    df = pd.concat([pd.read_parquet(p) for p in sorted(ROOT.glob(C.TASKS[task]["test_glob"]))],
                   ignore_index=True)
    return df["extra_info"].map(lambda v: v["intent"]).value_counts().to_dict()


def oracle_block(task: str, greedy: str, sampled: str, single: str) -> None:
    p1, p2, sg = gold_lane(greedy), gold_lane(sampled), gold_lane(single)
    keys = sorted(set(p1) & set(p2))
    intents = C.TASKS[task]["intents"]
    w = nat_weights(task)

    def per_row(pick) -> dict:
        return {k: C.metrics_from_ranks(*pick(p1[k], p2[k])) for k in keys}

    arms = {"greedy": lambda x, y: x,
            "sampled": lambda x, y: y,
            "best-of-2": lambda x, y: x if x[0].min() <= y[0].min() else y}
    vals = {nm: per_row(f) for nm, f in arms.items()}

    print(f"\n{'='*78}\n{task}: oracle-routed, n={len(keys):,}")
    for metric in ("ndcg10", "ndcg100"):
        print(f"\n  {metric}")
        print(f"  {'arm':12s} " + " ".join(f"{i[:9]:>10s}" for i in intents) + f" {'MACRO':>9s} {'nat-freq':>9s}")
        for nm, v in vals.items():
            means, ww = [], []
            for it in intents:
                sel = [v[k][metric] for k in keys if k[1] == it]
                if sel:
                    means.append(float(np.mean(sel)))
                    ww.append(w[it])
            macro = float(np.mean(means))
            nat = float(np.average(means, weights=ww))
            print(f"  {nm:12s} " + " ".join(f"{m:10.4f}" for m in means) + f" {macro:9.4f} {nat:9.4f}")

    # Delta against the trained single-query arm, paired on the rows both arms scored.
    shared = [k for k in keys if k in sg]
    print(f"\n  Delta over the trained single-query arm (paired bootstrap, n={len(shared):,})")
    for metric in ("ndcg10", "ndcg100"):
        s = np.array([C.metrics_from_ranks(*sg[k])[metric] for k in shared])
        for nm in ("greedy", "best-of-2"):
            a = np.array([vals[nm][k][metric] for k in shared])
            d, lo, hi, p = paired(a - s)
            print(f"    {metric:8s} {nm:10s} {d:+.4f}{stars(p):3s} [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")


# ------------------------------------------------------------------- label-free (Table 4)

def fused_ranks(task: str, arm: str) -> dict:
    """Per-row target ranks in the fused list, matching a1_fusion_eval.score_arm exactly.

    Three details are load-bearing and were wrong in an earlier version of this function: the fusion
    depth is 4096 on a pool task and 1000 on a catalogue one, lanes are fused in sorted order (which
    `interleave` and `budget_split` are sensitive to and the other three are not), and a target the
    fused list never returns falls back to the catalogue size rather than to the depth. With all
    three, the greedy pass reproduces every cell of Table~\ref{tab:fusion-strategies}.
    """
    a = F.Arm(task, arm)
    K = 4096 if a.pool_task else 1000
    out = {}
    for (row_id, gold), lanes in a.by_row.items():
        lists = [a.ranked(n, K) for _, n in sorted(lanes.items())]
        fused = F.fuse(lists, FUSION, K) if len(lists) > 1 else (
            lists[0][0][:K] if len(lists[0][0]) else np.zeros(0))
        keys = a.target_keys(0, list(F.observed_targets(a, row_id)))
        fallback = a.recs[next(iter(lanes.values()))]["catalog_size"] + 1
        if not len(fused) or not keys:
            out[(row_id, gold)] = (np.asarray([float(fallback)]), max(1, len(keys)))
        else:
            out[(row_id, gold)] = (F.ranks_in(np.asarray(fused), keys, fallback), len(keys))
    return out


def labelfree_dump(task: str, greedy: str, sampled: str) -> None:
    """Beauty and MIND: fuse each pass's lanes, then keep the better fused rank per row."""
    p1, p2 = fused_ranks(task, greedy), fused_ranks(task, sampled)
    keys = sorted(set(p1) & set(p2))
    z = np.load(ROOT / f"results/rebuttal/A1_fusion/{task}/raw/per_row_ndcg10.npz", allow_pickle=True)
    order = F.Arm(task, greedy).rows          # the row order a1_fusion_eval stored its arrays in
    pos = {k: i for i, k in enumerate(order)}

    print(f"\n{'='*78}\n{task}: label-free, fusion={FUSION}, n={len(keys):,}")
    for metric, prefix in (("ndcg10", ""), ("ndcg100", "N100::")):
        k_cut = 10 if metric == "ndcg10" else 100
        single = z[f"{prefix}trained single-query | —"]
        idx = np.array([pos[k] for k in keys])
        s = single[idx]
        row = {}
        for nm, pick in (("fused", lambda x, y: x),
                         ("best-of-2", lambda x, y: x if x[0].min() <= y[0].min() else y)):
            a = np.array([C.ndcg_from_ranks(*pick(p1[k], p2[k]), k_cut) for k in keys])
            row[nm] = a
            d, lo, hi, p = paired(a - s)
            print(f"  {metric:8s} {nm:10s} {a.mean():.4f}   single {s.mean():.4f}   "
                  f"delta {d:+.4f}{stars(p):3s} [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")


def labelfree_parquet(prefix: str) -> None:
    """The four replication datasets: ranks for every fusion strategy are already stored per row."""
    f1 = pd.read_parquet(ROOT / f"results/rebuttal/fusion_{prefix}__{prefix}trained_allfusion_rows.parquet")
    f2 = pd.read_parquet(ROOT / f"results/rebuttal/fusion_{prefix}__{prefix}trained_allfusion_t08_rows.parquet")
    col = f"rank_fused_{FUSION}"
    m = f1[["key", col, "rank_single", "rank_concat"]].merge(
        f2[["key", col]], on="key", suffixes=("_g", "_s"))
    MISS = 10 ** 9

    def nd(rank, k):
        r = np.asarray(rank, dtype=np.float64)
        r = np.where(r <= 0, MISS, r)
        return np.where(r <= k, 1.0 / np.log2(r + 1.0), 0.0)

    print(f"\n{'='*78}\n{prefix}: label-free, fusion={FUSION}, n={len(m):,}")
    for metric, k in (("ndcg10", 10), ("ndcg100", 100)):
        g, s2 = m[f"{col}_g"].to_numpy(), m[f"{col}_s"].to_numpy()
        best = np.minimum(np.where(g <= 0, MISS, g), np.where(s2 <= 0, MISS, s2))
        single = nd(m["rank_single"], k)
        print(f"  {metric:8s} none {nd(m['rank_concat'], k).mean():.4f}  single {single.mean():.4f}")
        for nm, arr in (("fused", nd(g, k)), ("best-of-2", nd(best, k))):
            d, lo, hi, p = paired(arr - single)
            print(f"  {metric:8s} {nm:10s} {arr.mean():.4f}   delta {d:+.4f}{stars(p):3s} "
                  f"[{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")


if __name__ == "__main__":
    oracle_block("amazon", "amazon__intentq", "amazon__intentq_t08", "amazon__single_trained")
    oracle_block("mind", "mind__intentq", "mind__intentq_t08", "mind__single_trained")
    labelfree_dump("amazon", "intentq", "intentq_t08")
    labelfree_dump("mind", "intentq", "intentq_t08")
    for p in ("vg", "cl", "sp", "st"):
        labelfree_parquet(p)
