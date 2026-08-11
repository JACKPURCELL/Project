"""Compare GRPO runs on the plateau average, not on a single checkpoint.

Why not just read off the best step: v7's validation macro NDCG@10 swings between 0.3932 and 0.4318
across the 19 validation points after step 220 -- a range of 0.039, while the run's *whole* gain from
step 0 to the plateau is 0.054. Picking either run's best point, or comparing two runs at the same
step, is reading noise. Two independent step-0 evaluations of the identical checkpoint under greedy
decoding already differ by 0.012 macro, so that is the floor even before training variance.

So the protocol here is: average every validation point in a window (default the last 100 steps),
report the per-intent means, and print the within-window spread next to the difference so it is
obvious whether a gap clears the noise.

The macro average hides the thing worth watching. On v7, `zeitgeist` *fell* 0.034 from step 0 while
the other three rose 0.065-0.084, and macro still went up. Per-intent columns are the point.

    python scripts/compare_runs.py v7=<name> v8=<name> [--window 300 400]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

LOGDIR = Path("logs/grpo_mind_candidate_aware/file")
INTENTS = ("personalized", "exploratory", "zeitgeist", "trending")
KEY = "val-aux/mind_candidate_aware_{}/{}/mean@1"


def curve(name: str, metric: str) -> list[tuple[int, list[float]]]:
    path = LOGDIR / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"no log at {path}")
    keys = [KEY.format(i, metric) for i in INTENTS]
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        data = rec.get("data", rec)
        if all(k in data for k in keys):
            out.append((int(rec.get("step", -1)), [float(data[k]) for k in keys]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="label=experiment_name")
    ap.add_argument("--window", nargs=2, type=int, default=[300, 400],
                    help="inclusive step range to average over")
    ap.add_argument("--metric", default="retrieval_reward",
                    help="retrieval_reward is NDCG@rank_topk; `aru` is the new reward")
    args = ap.parse_args()
    lo, hi = args.window

    table = {}
    for spec in args.runs:
        label, _, name = spec.partition("=")
        pts = curve(name or label, args.metric)
        win = [(s, v) for s, v in pts if lo <= s <= hi]
        if not win:
            print(f"! {label}: no validation points in [{lo},{hi}] "
                  f"(have {pts[0][0] if pts else '-'}..{pts[-1][0] if pts else '-'}); skipping")
            continue
        per = [[v[j] for _, v in win] for j in range(len(INTENTS))]
        macro = [sum(v) / len(INTENTS) for _, v in win]
        table[label] = {"n": len(win), "per": per, "macro": macro}

    if not table:
        raise SystemExit("nothing to compare")

    def cell(xs):
        return f"{st.mean(xs):.4f}" + (f" ±{st.stdev(xs):.4f}" if len(xs) > 1 else "")

    print(f"\n{args.metric} averaged over steps {lo}-{hi}\n")
    head = f"{'run':>10} {'n':>3} " + " ".join(f"{i[:12]:>14s}" for i in INTENTS) + f" {'MACRO':>14s}"
    print(head); print("-" * len(head))
    for label, d in table.items():
        print(f"{label:>10} {d['n']:>3} "
              + " ".join(f"{cell(p):>14s}" for p in d["per"])
              + f" {cell(d['macro']):>14s}")

    labels = list(table)
    if len(labels) == 2:
        a, b = labels
        print(f"\n{b} - {a}   (a gap smaller than the +- above is not a result)\n")
        row = f"{'delta':>10} {'':>3} "
        for j in range(len(INTENTS)):
            row += f"{st.mean(table[b]['per'][j]) - st.mean(table[a]['per'][j]):+14.4f}"
        row += f"{st.mean(table[b]['macro']) - st.mean(table[a]['macro']):+14.4f}"
        print(row)


if __name__ == "__main__":
    main()
