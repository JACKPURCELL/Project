"""best-of-2 on the label-free protocol, built on the project's own fusion module.

An earlier reimplementation of RRF here disagreed with the published MIND number by 0.009, because
`fusion.Arm.ranked` drops a lane whose generation did not parse while the reimplementation kept it -
and MIND stores the raw candidate order for such rows, so feeding it to RRF lets an arbitrary
ordering score above chance. Nothing is reimplemented now: arms, fusion, target selection and rank
extraction all come from `fusion`, so a greedy pass through this script reproduces the table exactly
and the only new quantity is the per-row choice between two passes.

That choice reads the held-out target, so the result is an oracle ceiling on a second sample rather
than a servable protocol.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ubuntu/Project/src")
sys.path.insert(0, "/home/ubuntu/Project/scripts/rebuttal")

import common as C          # noqa: E402
import fusion as F          # noqa: E402

TOP = 1000


def per_row_ranks(arm: F.Arm, how: str):
    """(row_id, gold_intent) -> (ranks of the observed targets in the fused list, n_targets).

    Keyed by the stratum, not the sample: a purchase that fires several rules is a separate entry per
    rule and the published protocol averages over those entries, which is why keying on row_id alone
    returned 2,039 rows instead of 2,048.
    """
    out = {}
    for (row_id, gold), lanes in arm.by_row.items():
        lists = [arm.ranked(n, TOP) for n in lanes.values()]
        fused = F.fuse(lists, how, TOP)
        tg = F.observed_targets(arm, row_id)
        keys = arm.target_keys(next(iter(lanes.values())), tg)
        if not len(fused) or not keys:
            out[(row_id, gold)] = (np.asarray([TOP + 1], dtype=np.float64), max(1, len(keys)))
            continue
        out[(row_id, gold)] = (F.ranks_in(np.asarray(fused), keys, TOP + 1), len(keys))
    return out


def metrics(rows, ks=(5, 10, 100)):
    o = {}
    for k in ks:
        o[f"R@{k}"] = float(np.mean([np.mean(r <= k) for r, _ in rows]))
        o[f"N@{k}"] = float(np.mean([C.ndcg_from_ranks(r, n, k) for r, n in rows]))
    o["MRR"] = float(np.mean([1.0 / r.min() for r, _ in rows]))
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--arm1", required=True, help="greedy arm name, e.g. intentq")
    ap.add_argument("--arm2", required=True, help="sampled arm name, e.g. intentq_t08")
    ap.add_argument("--fusion", default="rrf60", choices=F.FUSIONS)
    a = ap.parse_args()

    p1 = per_row_ranks(F.Arm(a.task, a.arm1), a.fusion)
    p2 = per_row_ranks(F.Arm(a.task, a.arm2), a.fusion)
    keys = sorted(set(p1) & set(p2))
    v1 = [p1[k] for k in keys]
    v2 = [p2[k] for k in keys]
    # keep whichever pass ranked a target highest for this row
    best = [x if x[0].min() <= y[0].min() else y for x, y in zip(v1, v2)]

    print(f"\n{a.task}  fusion={a.fusion}  n={len(keys):,}")
    hdr = ["R@5", "N@5", "R@10", "N@10", "R@100", "N@100", "MRR"]
    print(f"{'arm':40s} " + " ".join(f"{h:>8s}" for h in hdr))
    for nm, v in (("pass 1 (greedy, = the table)", v1),
                  ("pass 2 (sampled)", v2),
                  ("oracle best-of-2", best)):
        m = metrics(v)
        print(f"{nm:40s} " + " ".join(f"{m[h]:8.4f}" for h in hdr))


if __name__ == "__main__":
    main()
