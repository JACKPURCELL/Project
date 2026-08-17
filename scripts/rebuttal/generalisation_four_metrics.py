"""The main-text generalisation table at NDCG@{10,100} and Recall@{10,100}.

The published version of this table reported NDCG@10 only. Reporting the four together matters
here rather than being a formality: on these catalogues the decomposition margin is consistently
larger at 100 than at 10, so an @10-only table understates it — and on Video Games the @10 margin
under the label-free protocol is exactly zero while @100 is positive, which an @10-only table would
report as "no effect".

Every arm was regenerated so that the per-row rank is stored; the earlier runs kept NDCG@10 alone,
and a zero there is any rank past 10, so @100 could not be recovered. That regeneration also means
the absolute numbers move slightly against the published table (at most 0.0035, most under 0.0016,
no sign changes): greedy decoding is not bit-reproducible across runs because batch composition
changes the reduction order, and a flipped token cascades. The whole table is taken from the new
run so that no cell is mixed across runs.

Significance is a paired bootstrap over rows shared by the two arms, 10,000 resamples, computed
separately for each metric.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
OUT = ROOT / "results/rebuttal/GENERALISATION_FOUR_METRICS.md"
METRICS = ("ndcg10", "ndcg100", "recall10", "recall100")
PRETTY = {"ndcg10": "N@10", "ndcg100": "N@100", "recall10": "R@10", "recall100": "R@100"}
DATASETS = [("vg", "Video Games"), ("cl", "Clothing"), ("sp", "Sports"), ("st", "Steam")]
BOOT = 10_000


def rows(prefix: str, label: str) -> pd.DataFrame | None:
    p = ROOT / f"results/rebuttal/transfer_{prefix}__{label}_rows.parquet"
    return pd.read_parquet(p) if p.exists() else None


def js(prefix: str, label: str) -> dict | None:
    p = ROOT / f"results/rebuttal/transfer_{prefix}__{label}.json"
    return json.loads(p.read_text()) if p.exists() else None


def paired(prefix: str, a: str, b: str) -> dict[str, tuple[float, float, float, float, int]]:
    """Per-metric (delta, lo, hi, p, n) over the purchases both arms scored.

    Rows are collapsed to one value per purchase first: a per-intent arm contributes several rows
    per purchase and a single-query arm one, so resampling raw rows would weight purchases by how
    many intent rules fired on them and would not pair.
    """
    A, B = rows(prefix, a), rows(prefix, b)
    if A is None or B is None:
        return {}
    out = {}
    for m in METRICS:
        x = A.groupby("key")[m].mean()
        y = B.groupby("key")[m].mean()
        k = x.index.intersection(y.index)
        d = (x[k] - y[k]).to_numpy()
        if d.size == 0:
            continue
        rng = np.random.default_rng(0)
        idx = rng.integers(0, d.size, size=(BOOT, d.size))
        bs = d[idx].mean(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        out[m] = (float(d.mean()), float(lo), float(hi), float(p), int(d.size))
    return out


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def main() -> None:
    L: list[str] = ["# Generalisation at NDCG@{10,100} and Recall@{10,100}", "",
                    __doc__.split("\n\n", 1)[1].strip(), "",
                    "## Absolute numbers (oracle-routed MACRO over the four intents)", ""]
    arms = [("base_perintent", "Base 4B, per-intent (zero-shot)"),
            ("base_single", "Base 4B, multi-intent single query"),
            ("{p}trained_single", "Multi-intent single query, trained in domain"),
            ("beautytrained_perintent", "Beauty-trained, per-intent (transfer)"),
            ("{p}trained_perintent", "INTENT-Q (trained in domain, per-intent)")]
    for m in METRICS:
        L += [f"### {PRETTY[m]}", "",
              "| Arm | " + " | ".join(n for _, n in DATASETS) + " |",
              "|---|" + "---|" * len(DATASETS)]
        for lab, desc in arms:
            cells = []
            for p, _ in DATASETS:
                d = js(p, lab.format(p=p))
                cells.append(f"{d[f'macro_{m}']:.4f}" if d else "n/a")
            L.append(f"| {desc} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## Difference rows (paired bootstrap, 10,000 resamples)", ""]
    comps = [("decomposition, base model", "base_perintent", "base_single"),
             ("decomposition, after training", "{p}trained_perintent", "{p}trained_single"),
             ("transfer over the base model", "beautytrained_perintent", "base_perintent"),
             ("in-domain training over transfer", "{p}trained_perintent",
              "beautytrained_perintent")]
    for name, a, b in comps:
        L += [f"### $\\Delta$ {name}", "",
              "| Dataset | " + " | ".join(PRETTY[m] for m in METRICS) + " | n |",
              "|---|" + "---|" * (len(METRICS) + 1)]
        for p, pretty in DATASETS:
            r = paired(p, a.format(p=p), b.format(p=p))
            if not r:
                L.append(f"| {pretty} | " + " | ".join("n/a" for _ in METRICS) + " | — |")
                continue
            cells = [f"{r[m][0]:+.4f}{stars(r[m][3])}" for m in METRICS]
            L.append(f"| {pretty} | " + " | ".join(cells) + f" | {r[METRICS[0]][4]:,} |")
        L.append("")

    L += ["## Label-free protocol (A1): no intent label read anywhere", "",
          "Steam already had this; Video Games, Clothing and Sports are new. `concat` is the "
          "no-generation floor — the raw context blocks used as the query, no LLM in the loop, "
          "extracted with the same spans as the published Beauty floor.", "",
          "| Dataset | arm | " + " | ".join(PRETTY[m] for m in METRICS) + " |",
          "|---|---|" + "---|" * len(METRICS)]
    for p, pretty in DATASETS:
        for lab in ("base", f"{p}trained" if p != "st" else "steamtrained"):
            f = ROOT / f"results/rebuttal/fusion_{p}__{lab}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            for arm in ("fused", "single", "concat"):
                if f"{arm}_ndcg10" not in d:
                    continue
                vals = " | ".join(f"{d[f'{arm}_{m}']:.4f}" for m in METRICS)
                L.append(f"| {pretty} | {lab} {arm} | {vals} |")
    L.append("")
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
