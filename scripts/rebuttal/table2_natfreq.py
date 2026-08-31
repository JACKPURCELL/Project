"""Table 2's four replication columns under natural-frequency weighting.

The Beauty block weights the four intents by Table 1's shares; these columns use each catalogue's
own shares, which are the ones Table~\\ref{tab:newdata} already reports. A single-query arm has one
row per purchase and is credited to every intent that fired on it, via the `labels` column, which is
the attribution `category_transfer_eval` itself uses.
"""
from __future__ import annotations
import glob
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("/home/ubuntu/Project")
R = ROOT / "results/rebuttal"
MISS = 10 ** 9
INT = ["personalized", "complementary", "trending", "brand_loyalty"]


def shares(prefix: str) -> dict[str, float]:
    """Natural intent frequency of the catalogue's labelled test rows."""
    d = pd.concat([pd.read_parquet(f) for f in
                   sorted(glob.glob(str(ROOT / f"data/processed/{prefix}_multi_intent/test-*.parquet")))],
                  ignore_index=True)
    v = d["extra_info"].map(lambda e: e["intent"]).value_counts(normalize=True)
    return {i: float(v.get(i, 0.0)) for i in INT}


def _ndcg(rank, k):
    r = np.where(np.asarray(rank, dtype=float) <= 0, MISS, np.asarray(rank, dtype=float))
    return np.where(r <= k, 1.0 / np.log2(r + 1.0), 0.0)


def natfreq(prefix: str, label: str, best_of_2: bool = False) -> dict[int, float] | None:
    f = R / f"transfer_{prefix}__{label}_rows.parquet"
    if not f.exists():
        return None
    a = pd.read_parquet(f)
    if best_of_2:
        t = R / f"transfer_{prefix}__{label}_t08_rows.parquet"
        if not t.exists():
            return None
        b = pd.read_parquet(t)[["key", "intent", "rank"]]
        m = a[["key", "intent", "labels", "rank"]].merge(b, on=["key", "intent"], suffixes=("_g", "_s"))
        a = m.assign(rank=np.minimum(m["rank_g"].replace(0, MISS), m["rank_s"].replace(0, MISS)))
    w = shares(prefix)
    out = {}
    for k in (10, 100):
        a[f"n{k}"] = _ndcg(a["rank"], k)
        per = {}
        for i in INT:
            # a per-intent arm owns one lane; a single-query arm is credited to every intent it fired
            sel = a[a["intent"] == i] if (a["intent"] == i).any() else \
                  a[a["labels"].fillna("").str.split(",").apply(lambda L: i in L)]
            if len(sel):
                per[i] = float(sel[f"n{k}"].mean())
        out[k] = float(sum(per[i] * w[i] for i in per) / sum(w[i] for i in per))
    return out


if __name__ == "__main__":
    ARMS = [("Concat-ctx (no generation)", "base_concat", False),
            ("Single query, all intents", "base_single", False),
            ("  the same, trained", "{p}trained_single", False),
            ("Base, per-intent (0-shot)", "base_perintent", False),
            ("INTENT-Q (trained, per-intent)", "{p}trained_perintent", True)]
    print(f"{'arm':32s} " + " ".join(f"{p:>18s}" for p in ("vg", "cl", "sp", "st")))
    for name, lab, b2 in ARMS:
        cells = []
        for p in ("vg", "cl", "sp", "st"):
            o = natfreq(p, lab.format(p=p), b2)
            cells.append(f"{o[10]:.4f}/{o[100]:.4f}" if o else "n/a")
        print(f"{name:32s} " + " ".join(f"{c:>18s}" for c in cells))
