"""Per-intent best-of-2 on the oracle-routed protocol, from the two artefact dumps.

Tables 2 and 3 score each lane against its own intent's target, so the selection has to happen per
lane rather than on the fused list: for each (row, intent) the better of the greedy and the sampled
pass is kept. That is the same oracle selection as the fused best-of-2 - it reads the held-out target
to decide which pass to keep - just applied at the granularity those tables report.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict


def load(stem):
    return [json.loads(l) for l in open(f"{stem}.jsonl") if l.strip()]


def lane_ranks(rows):
    """(row_id, gold_intent, intent) -> the target's rank in that lane's full-catalogue ranking."""
    out = {}
    for r in rows:
        gr = r["target_global_ranks"]
        gr = json.loads(gr) if isinstance(gr, str) else gr
        rank = int(gr[0]) if gr and gr[0] else 0
        out[(r["row_id"], r.get("gold_intent"), r["intent"])] = rank
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass1", required=True)
    ap.add_argument("--pass2", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--name", default="")
    a = ap.parse_args()

    p1, p2 = lane_ranks(load(a.pass1)), lane_ranks(load(a.pass2))
    keys = sorted(set(p1) & set(p2))

    def ndcg(r):
        return 1.0 / math.log2(r + 1) if r and r <= a.k else 0.0

    # Tables 2 and 3 score a row under its gold intent, so only the matching lane counts
    per = defaultdict(lambda: {"g": [], "s": [], "b": []})
    for key in keys:
        row_id, gold, intent = key
        if intent != gold:
            continue
        g, s = p1[key], p2[key]
        best = min(g or 10 ** 9, s or 10 ** 9)
        best = 0 if best >= 10 ** 9 else best
        per[gold]["g"].append(ndcg(g))
        per[gold]["s"].append(ndcg(s))
        per[gold]["b"].append(ndcg(best))

    print(f"\n{a.name or a.pass1}   NDCG@{a.k}, gold-routed lanes")
    print(f"{'intent':16s} {'greedy':>8s} {'sampled':>8s} {'best-of-2':>10s} {'n':>6s}")
    tot = {"g": [], "s": [], "b": []}
    for it in sorted(per):
        d = per[it]
        n = len(d["g"])
        print(f"{it:16s} {sum(d['g'])/n:8.4f} {sum(d['s'])/n:8.4f} {sum(d['b'])/n:10.4f} {n:6d}")
        for k in tot:
            tot[k].append(sum(d[k]) / n)
    m = len(tot["g"])
    print(f"{'MACRO':16s} {sum(tot['g'])/m:8.4f} {sum(tot['s'])/m:8.4f} {sum(tot['b'])/m:10.4f}")


if __name__ == "__main__":
    main()
