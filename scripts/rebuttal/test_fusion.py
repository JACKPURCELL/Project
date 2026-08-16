"""Hand-checked tests for the primitives the headline results rest on.

Every A/C/G number is a function of `fuse`, `ranks_in`, `metrics_from_ranks` and
`paired_bootstrap`. A silent bug in any of them would be invisible in the output tables, so each is
checked against a value computed by hand rather than against itself.

    python scripts/rebuttal/test_fusion.py
"""
from __future__ import annotations

import math
import sys

import numpy as np

sys.path[:0] = ["/home/ubuntu/Project/src", "/home/ubuntu/Project/scripts/rebuttal"]
import common as C  # noqa: E402
import fusion as F  # noqa: E402

A = (np.array([10, 20, 30, 40]), np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32))
B = (np.array([20, 50, 10, 60]), np.array([0.95, 0.5, 0.4, 0.3], dtype=np.float32))
fails = []


def check(name, got, want):
    ok = got == want if not isinstance(want, float) else abs(got - want) < 1e-9
    print(f"{'ok ' if ok else 'FAIL'}  {name}: {got}" + ("" if ok else f"  != {want}"))
    if not ok:
        fails.append(name)


# RRF: score(x) = sum_j 1/(k + rank_j(x)), computed by hand for k=60
hand = {10: 1 / 61 + 1 / 63, 20: 1 / 62 + 1 / 61, 30: 1 / 63, 40: 1 / 64, 50: 1 / 62, 60: 1 / 64}
check("rrf60 order", F.fuse([A, B], "rrf60", 10).tolist(),
      [k for k, _ in sorted(hand.items(), key=lambda kv: -kv[1])])
check("interleave order", F.fuse([A, B], "interleave", 10).tolist(), [10, 20, 50, 30, 40, 60])
check("budget_split fills to K", F.fuse([A, B], "budget_split", 4).tolist(), [10, 20, 50, 30])
check("zmax puts B's top first", F.fuse([A, B], "zmax", 10).tolist()[0], 20)
check("single lane passes through", F.fuse([A], "rrf60", 3).tolist(), [10, 20, 30])
check("no lanes -> empty", len(F.fuse([], "rrf60", 3)), 0)

# ranks are 1-based and misses take the fallback
check("ranks_in", F.ranks_in(np.array([7, 3, 9, 1, 5]), [9, 1], 100).tolist(), [3.0, 4.0])
check("ranks_in miss", F.ranks_in(np.array([7, 3]), [9], 100).tolist(), [100.0])

# binary-relevance NDCG@10 with two positives at ranks 3 and 4
r = np.array([3.0, 4.0])
idcg = 1 / math.log2(2) + 1 / math.log2(3)
dcg = 1 / math.log2(4) + 1 / math.log2(5)
m = C.metrics_from_ranks(r, 2)
check("ndcg10", round(m["ndcg10"], 9), round(dcg / idcg, 9))
check("mrr", round(m["mrr"], 9), round(1 / 3, 9))
check("recall10", m["recall10"], 1.0)
check("recall100 with a miss", C.metrics_from_ranks(np.array([3.0, 400.0]), 2)["recall100"], 0.5)
check("hr10 false when all deep", C.metrics_from_ranks(np.array([40.0]), 1)["hr10"], 0.0)

# a paired bootstrap of an arm against itself must be exactly zero and never significant
b = F.paired_bootstrap(np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.2, 0.3]))
check("self-comparison diff", b["diff"], 0.0)
check("self-comparison p", b["p"], 1.0)
check("self-comparison ties", b["tied"], 3)
b2 = F.paired_bootstrap(np.array([1.0] * 50), np.array([0.0] * 50))
check("constant shift diff", b2["diff"], 1.0)
check("constant shift p", b2["p"], 0.0)

# the two averaging conventions on a task with known Table 1 shares
gold = ["exact"] * 2 + ["substitute"] * 2 + ["complement"] * 2
vals = np.array([1.0, 1.0, 0.0, 0.0, 0.5, 0.5])
macro, nat = F.macro_and_natfreq("esci", vals, gold)
check("macro", round(macro, 9), round((1.0 + 0.0 + 0.5) / 3, 9))
check("nat-freq wtd", round(nat, 9),
      round((1.0 * 76.1 + 0.0 * 21.6 + 0.5 * 2.3) / 100.0, 9))

print("\n" + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
