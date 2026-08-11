"""Paired per-row comparison of two arms, on the rows they both scored.

Subtracting two published means is not enough at this sample size. The protocol evaluates 512 rows
per intent, and per-row NDCG@10 is close to bimodal, so the standard error of a single arm's mean is
large -- large enough that the 0.02-scale deltas at stake here disappear into it. What survives is
the *paired* difference: both arms see the identical rows, so the between-row variance cancels and
the question becomes whether d = a - b is centred away from zero.

Reports, per intent and overall:
  * both means, the paired mean difference, and its standard error over rows
  * how many rows moved up, down, and not at all -- a mean shift carried by three rows out of 512
    looks the same as a broad one until you count them
  * a sign test on the rows that moved, which assumes nothing about the shape of the differences

Rows are matched on (intent, row_id) when the dumps carry an id, else on position within intent,
and any row missing from either arm is dropped from both.

    python scripts/paired_compare.py reports/protocol_eval/v7.rows.jsonl reports/protocol_eval/v8.rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path


def load(path: str) -> dict[tuple[str, object], float]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    per_intent_seq: dict[str, int] = defaultdict(int)
    out: dict[tuple[str, object], float] = {}
    for r in rows:
        intent = str(r.get("intent", ""))
        # eval_candidate_aware_testset.py dumps the sampled row index as `i`, and the sample is
        # drawn with a fixed seed, so `i` matches across arms. Fall back through the other names in
        # case a dump came from a different script.
        key = next((r[k] for k in ("i", "row_id", "uid", "id") if k in r), None)
        if key is None:                      # no id in the dump: fall back to order within intent
            key = per_intent_seq[intent]
            per_intent_seq[intent] += 1
        val = r.get("ndcg10", r.get("ndcg@10"))
        if val is not None:
            out[(intent, key)] = float(val)
    return out


def sign_test_p(n_up: int, n_down: int) -> float:
    """Two-sided exact binomial p under H0: an improvement is as likely as a regression."""
    n = n_up + n_down
    if n == 0:
        return 1.0
    k = min(n_up, n_down)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("arm")
    ap.add_argument("--names", default="", help="comma-separated labels, e.g. v7,v8")
    args = ap.parse_args()
    a, b = load(args.baseline), load(args.arm)
    na, nb = (args.names.split(",") + ["", ""])[:2] if args.names else (
        Path(args.baseline).stem.split(".")[0], Path(args.arm).stem.split(".")[0])

    shared = sorted(set(a) & set(b), key=lambda k: (k[0], str(k[1])))
    dropped = len(set(a) ^ set(b))
    if not shared:
        raise SystemExit("no rows in common -- are these dumps from the same protocol?")

    by_intent: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for k in shared:
        by_intent[k[0]].append((a[k], b[k]))

    print(f"\npaired on {len(shared)} rows both arms scored"
          + (f"  ({dropped} unmatched rows dropped)" if dropped else ""))
    print(f"{'intent':14s} {'n':>5s} {na:>9s} {nb:>9s} {'paired d':>10s} {'SE':>8s} "
          f"{'up':>5s} {'down':>5s} {'tied':>5s} {'sign p':>8s}")
    print("-" * 92)

    rows = list(by_intent.items()) + [("OVERALL", [p for v in by_intent.values() for p in v])]
    for intent, pairs in rows:
        d = [y - x for x, y in pairs]
        up = sum(1 for x in d if x > 1e-12)
        down = sum(1 for x in d if x < -1e-12)
        tied = len(d) - up - down
        se = st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
        print(f"{intent:14s} {len(d):5d} {st.mean(x for x, _ in pairs):9.4f} "
              f"{st.mean(y for _, y in pairs):9.4f} {st.mean(d):+10.4f} {se:8.4f} "
              f"{up:5d} {down:5d} {tied:5d} {sign_test_p(up, down):8.3f}")

    print("\n`paired d` is the mean of per-row differences; +- 2*SE is the interval that matters, not"
          "\nthe gap between the two mean columns. `tied` counts rows where nothing changed at all --"
          "\nif that dominates, the headline shift rests on very few rows.")


if __name__ == "__main__":
    main()
