"""Label-free fused scores on the no-intent complement, with the rule-firing split for reference.

Only the fused protocol is reported: these rows have no gold intent, so oracle routing and the
per-intent columns are undefined rather than merely unavailable. Every arm is scored on the same
rows, so the paired comparisons are exact.
"""
from __future__ import annotations

import sys
sys.path[:0] = ["/home/ubuntu/Project/scripts/rebuttal", "/home/ubuntu/Project/src"]

import numpy as np
import fusion as F
from a1_fusion_eval import score_arm

TASK = "amazon_nointent"
ARMS = [("no-generation (concat-ctx)", "concat", None),
        ("base per-intent", "base_perintent", "advance"),
        ("trained single-query", "single_trained", None),
        ("INTENT-Q", "intentq", "advance"),
        ("MultiQuery-RL", "mqrl", "advance")]
HOWS = ["rrf60", "rrf10", "interleave", "zmax", "budget_split", "advance"]


def main() -> None:
    arms = {}
    for _, name, _ in ARMS:
        if (F.RAW / f"{TASK}__{name}.jsonl").exists():
            arms[name] = F.Arm(TASK, name)
    if not arms:
        raise SystemExit("no dumps for the no-intent split yet")
    ref = arms.get("intentq") or next(iter(arms.values()))
    rows = ref.rows
    print(f"{TASK}: {len(rows)} rows; arms {list(arms)}\n")
    for n, a in arms.items():
        missing = sum(1 for r in rows if r not in a.by_row)
        if missing:
            print(f"  WARNING {n}: {missing}/{len(rows)} rows missing")

    store: dict[str, np.ndarray] = {}
    print("| Arm | Fusion | NDCG@10 | NDCG@100 | Recall@10 | Recall@100 | MRR |")
    print("|---|---|---|---|---|---|---|")
    for label, name, how in ARMS:
        if name not in arms:
            continue
        hows = [how] if how is None else HOWS
        for h in hows:
            r = score_arm(arms[name], h, rows)
            key = f"{label} | {h or '—'}"
            store[key] = r["ndcg10"]
            store["N100::" + key] = r["ndcg100"]
            print(f"| {label} | {h or '—'} | {r['ndcg10'].mean():.4f} | {r['ndcg100'].mean():.4f} | "
                  f"{r['recall10'].mean():.4f} | {r['recall100'].mean():.4f} | {r['mrr'].mean():.4f} |")

    base = "no-generation (concat-ctx) | —"
    print(f"\n配对 bootstrap, 参照 = {base}\n")
    print("| Arm | Fusion | Δ N@10 | 95% CI | p | Δ N@100 | p |")
    print("|---|---|---|---|---|---|---|")
    for key in list(store):
        if key.startswith("N100::") or key == base:
            continue
        d = F.paired_bootstrap(store[key], store[base])
        d100 = F.paired_bootstrap(store["N100::" + key], store["N100::" + base])
        arm, how = key.split(" | ")
        print(f"| {arm} | {how} | {d['diff']:+.4f} | [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}] | "
              f"{d['p']:.3f} | {d100['diff']:+.4f} | {d100['p']:.3f} |")

    iq, mq = "INTENT-Q | advance", "MultiQuery-RL | advance"
    if iq in store and mq in store:
        d = F.paired_bootstrap(store[mq], store[iq])
        d100 = F.paired_bootstrap(store["N100::" + mq], store["N100::" + iq])
        print(f"\nMultiQuery-RL − INTENT-Q (advance): "
              f"N@10 {d['diff']:+.4f} [{d['ci_lo']:+.4f},{d['ci_hi']:+.4f}] p={d['p']:.3f}; "
              f"N@100 {d100['diff']:+.4f} p={d100['p']:.3f}")


if __name__ == "__main__":
    main()
