"""5-intent policy vs the published 4-intent one, on the 5-rule test sample.

Both arms cover the same rows, so every comparison is paired. Reported label-free (fusion over all
lanes) and, separately, oracle-routed — the latter only over the four shared intents, since the
published policy has no category_shift lane to route to.
"""
from __future__ import annotations

import sys
sys.path[:0] = ["/home/ubuntu/Project/scripts/rebuttal", "/home/ubuntu/Project/src"]

import numpy as np
import fusion as F
from a1_fusion_eval import score_arm

HOWS = ["rrf60", "rrf10", "interleave", "zmax", "budget_split", "advance"]


def main() -> None:
    a5 = F.Arm("amazon5", "intentq5")
    a4 = F.Arm("amazon5_4lane", "intentq4")
    rows = a5.rows
    shared = [r for r in rows if r in a4.by_row and r in a5.by_row]
    print(f"rows: {len(rows)} (5-lane) / paired on {len(shared)}\n")

    store = {}
    print("| Arm | Lanes | Fusion | NDCG@10 | NDCG@100 | Recall@10 | Recall@100 |")
    print("|---|---|---|---|---|---|---|")
    for label, arm, n in (("INTENT-Q (published)", a4, 4), ("INTENT-Q + category_shift", a5, 5)):
        for how in HOWS:
            r = score_arm(arm, how, shared)
            store[f"{label}|{how}"] = r
            print(f"| {label} | {n} | {how} | {r['ndcg10'].mean():.4f} | {r['ndcg100'].mean():.4f} | "
                  f"{r['recall10'].mean():.4f} | {r['recall100'].mean():.4f} |")

    print("\n配对 bootstrap (5 lane − 4 lane), 同一融合规则\n")
    print("| Fusion | Δ N@10 | 95% CI | p | Δ N@100 | p |")
    print("|---|---|---|---|---|---|")
    for how in HOWS:
        a = store[f"INTENT-Q (published)|{how}"]
        b = store[f"INTENT-Q + category_shift|{how}"]
        d = F.paired_bootstrap(b["ndcg10"], a["ndcg10"])
        d2 = F.paired_bootstrap(b["ndcg100"], a["ndcg100"])
        print(f"| {how} | {d['diff']:+.4f} | [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}] | {d['p']:.3f} | "
              f"{d2['diff']:+.4f} | {d2['p']:.3f} |")

    print("\n分层: 按该行的 gold intent\n")
    print("| gold intent | n | 4-lane N@10 | 5-lane N@10 |")
    print("|---|---|---|---|")
    a = store["INTENT-Q (published)|advance"]; b = store["INTENT-Q + category_shift|advance"]
    golds = np.array([g for _, g in shared])
    for g in sorted(set(golds.tolist())):
        m = golds == g
        print(f"| {g} | {int(m.sum())} | {a['ndcg10'][m].mean():.4f} | {b['ndcg10'][m].mean():.4f} |")


if __name__ == "__main__":
    main()
