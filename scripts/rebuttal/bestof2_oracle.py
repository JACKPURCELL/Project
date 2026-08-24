"""best-of-2 on the oracle-routed protocol, scored the way `dump_artifacts` scores it.

Tables 2 and 3 route each row to its gold intent and score that lane against the row's own targets
with the multi-positive NDCG. Reproducing that by hand went wrong on MIND - a single-target rank gave
MACRO 0.4290 against the table's 0.438 - so the metric here is `common.metrics_from_ranks`, the same
call `dump_artifacts` makes, over the same filters: the gold lane only, and rows whose target is in
the ranked space.

For each row the pass whose gold lane ranked a target highest is kept, which reads the held-out target
and is therefore an oracle ceiling on a second sample, not a servable protocol.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/Project/src")
sys.path.insert(0, "/home/ubuntu/Project/scripts/rebuttal")

import common as C          # noqa: E402


def gold_lane_rows(stem: str):
    """(row_id, gold_intent) -> (ranks array, n_targets), for the gold lane only."""
    out = {}
    for line in open(f"{stem}.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["intent"] not in ("single", r["gold_intent"]):
            continue
        if r["n_target_in_catalog"] == 0:
            continue
        out[(r["row_id"], r["gold_intent"])] = (np.asarray(r["target_global_ranks"]),
                                                len(r["target_ids"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--pass1", required=True)
    ap.add_argument("--pass2", required=True)
    a = ap.parse_args()

    p1, p2 = gold_lane_rows(a.pass1), gold_lane_rows(a.pass2)
    keys = sorted(set(p1) & set(p2))
    intents = C.TASKS[a.task]["intents"]

    def table(pick):
        per = {}
        for k in keys:
            ranks, n = pick(p1[k], p2[k])
            m = C.metrics_from_ranks(ranks, n)
            per.setdefault(k[1], []).append((m["ndcg10"], m["ndcg100"]))
        return per

    arms = {
        "greedy": lambda x, y: x,
        "sampled": lambda x, y: y,
        "best-of-2": lambda x, y: x if x[0].min() <= y[0].min() else y,
    }
    res = {nm: table(f) for nm, f in arms.items()}

    for metric, i in (("NDCG@10", 0), ("NDCG@100", 1)):
        print(f"\n{a.task}  {metric}  (oracle-routed, n={len(keys):,})")
        print(f"{'arm':12s} " + " ".join(f"{it[:9]:>10s}" for it in intents) + f" {'MACRO':>9s}")
        for nm in arms:
            per = res[nm]
            means = [float(np.mean([v[i] for v in per[it]])) for it in intents if it in per]
            cells = " ".join(f"{m:10.4f}" for m in means)
            print(f"{nm:12s} {cells} {float(np.mean(means)):9.4f}")


if __name__ == "__main__":
    main()
