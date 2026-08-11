"""Held-out selection of (strategy, K) per intent for the text-concat variants.

The per-intent optima in CONCAT_mind_*.md are picked on the same 512 rows they are reported on, over
~12 candidate variants — that is test-set selection and it overstates the gain. Here the variant is
chosen on one half of each intent's rows and scored on the other (2-fold, averaged), matching the
protocol already used for the alpha sweep in explore_fusion_mind.py.

`gen only` and `fuse 0.5` need no selection, so they are unaffected and act as reference points.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

INTENTS = ["personalized", "exploratory", "zeitgeist"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquets", nargs="+", required=True)
    ap.add_argument("--out", default="reports/fusion/CONCAT_holdout.md")
    args = ap.parse_args()

    frames = [pd.read_parquet(p) for p in args.parquets]
    base = frames[0]
    d = base.copy()
    for f in frames[1:]:
        if len(f) != len(base) or not (f["intent"].to_numpy() == base["intent"].to_numpy()).all():
            raise SystemExit("row sets differ between parquets; cannot merge")
        for c in f.columns:
            if c not in d.columns:
                d[c] = f[c].to_numpy()

    cands = [c for c in d.columns
             if any(c.startswith(p) for p in ("kw-", "new-", "head-")) and not c.startswith("_")]
    print(f"{len(d)} rows, {len(cands)} candidate variants: {', '.join(sorted(cands))}")

    rows, mac_gen, mac_hold, mac_fuse, mac_best = [], [], [], [], []
    for it in INTENTS:
        b = d[d.intent == it].reset_index(drop=True)
        rng = np.random.default_rng(7)
        fold = rng.permutation(len(b)) % 2
        scores, picked = [], []
        for f in (0, 1):
            tr, te = b[fold == f], b[fold == 1 - f]
            best = max(cands, key=lambda c: tr[c].mean())
            picked.append(best)
            scores.append(te[best].mean())
        hold = float(np.mean(scores))
        insample = max(cands, key=lambda c: b[c].mean())
        rows.append((it, b["gen only"].mean(), b["fuse 0.5"].mean(), hold, "/".join(picked),
                     insample, b[insample].mean(), b["oracle a"].mean()))
        mac_gen.append(b["gen only"].mean()); mac_hold.append(hold)
        mac_fuse.append(b["fuse 0.5"].mean()); mac_best.append(b[insample].mean())

    L = ["# MIND text-concat: held-out variant selection", "",
         f"- {len(d)} rows, `trending` excluded. Variant chosen on one half of each intent, scored on",
         "  the other (2-fold, averaged). `gen only` and `fuse 0.5` are untuned reference points.",
         f"- Candidate pool: {len(cands)} variants — " + ", ".join(sorted(cands)), "",
         "| intent | gen only | fuse a=0.5 | **concat (held-out)** | picked per fold | vs gen | vs fusion |",
         "|---|---|---|---|---|---|---|"]
    for it, g, fz, h, pk, _, _, _ in rows:
        L.append(f"| {it} | {g:.4f} | {fz:.4f} | **{h:.4f}** | {pk} | {h-g:+.4f} | {h-fz:+.4f} |")
    G, H, F = np.mean(mac_gen), np.mean(mac_hold), np.mean(mac_fuse)
    L.append(f"| **MACRO** | {G:.4f} | {F:.4f} | **{H:.4f}** | | **{H-G:+.4f}** | **{H-F:+.4f}** |")

    L += ["", "For reference, the in-sample optimum (what the per-intent tables report) and the ceiling:",
          "", "| intent | in-sample best | its NDCG | held-out | selection cost | per-row oracle alpha |",
          "|---|---|---|---|---|---|"]
    for it, _, _, h, _, ins, insv, orc in rows:
        L.append(f"| {it} | {ins} | {insv:.4f} | {h:.4f} | {h-insv:+.4f} | {orc:.4f} |")
    Path(args.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
