"""Emit the main-text generalisation tables at all four metrics.

Split into two tables rather than one. The published table put five datasets in the columns and
four arms in the rows at NDCG@10 alone; carrying four metrics through that shape would need either
twenty columns or twenty-seven rows. Absolute numbers and difference rows answer different
questions and are read separately anyway, so they get a table each, with the metric as a row group.

Beauty's column comes from the A1 artefact dumps (`results/rebuttal/raw/amazon__*.jsonl`), which
store the per-row rank; the other four come from the refreshed transfer evals. Both are the
oracle-routed macro over the four intents, and both now store ranks, so the four metrics are exact
rather than re-derived.
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
BOOT = 10_000
M = ("ndcg10", "ndcg100", "recall10", "recall100")
LABEL = {"ndcg10": r"NDCG@10", "ndcg100": r"NDCG@100",
         "recall10": r"Recall@10", "recall100": r"Recall@100"}
DS = [("amazon", "Beauty"), ("vg", "Video Games"), ("cl", "Clothing"),
      ("sp", "Sports"), ("st", "Steam")]
ARMS = [("base_perintent", r"Base 4B, per-intent (zero-shot)"),
        ("{p}trained_single", r"Multi-intent single query, trained in domain"),
        ("beautytrained_perintent", r"Beauty-trained, per-intent (transfer)"),
        ("{p}trained_perintent", r"\sys (trained in domain, per-intent)")]
BEAUTY_ARM = {"base_perintent": "base_perintent", "{p}trained_single": "single_trained",
              "beautytrained_perintent": None, "{p}trained_perintent": "intentq",
              "base_single": "base_single"}


def metrics_of(rank: int) -> dict[str, float]:
    g = 1.0 / math.log2(rank + 1) if rank else 0.0
    return {"ndcg10": g if 0 < rank <= 10 else 0.0,
            "ndcg100": g if 0 < rank <= 100 else 0.0,
            "recall10": float(0 < rank <= 10), "recall100": float(0 < rank <= 100)}


def beauty_rows(arm: str) -> dict[str, tuple[str, int]]:
    out = {}
    for line in (ROOT / f"results/rebuttal/raw/amazon__{arm}.jsonl").open():
        r = json.loads(line)
        if not r.get("parsed"):
            continue
        tr = [int(x) for x in (r.get("target_global_ranks") or []) if x]
        if not tr:
            continue
        lane = str(r.get("intent") or "single")
        gold = str(r.get("gold_intent") or lane)
        if lane != "single" and lane != gold:
            continue
        out[f'{r.get("row_id")}|{gold}'] = (gold, tr[0])
    return out


def cat_rows(prefix: str, label: str):
    p = ROOT / f"results/rebuttal/transfer_{prefix}__{label}_rows.parquet"
    return pd.read_parquet(p) if p.exists() else None


def absolute(prefix: str, arm_tpl: str) -> dict[str, float] | None:
    if prefix == "amazon":
        a = BEAUTY_ARM.get(arm_tpl)
        if a is None:
            return None
        per = collections.defaultdict(list)
        for g, rk in beauty_rows(a).values():
            per[g].append(metrics_of(rk))
        return {m: float(np.mean([np.mean([x[m] for x in v]) for v in per.values()])) for m in M}
    d = ROOT / f"results/rebuttal/transfer_{prefix}__{arm_tpl.format(p=prefix)}.json"
    if not d.exists():
        return None
    j = json.loads(d.read_text())
    return {m: j[f"macro_{m}"] for m in M}


def delta(prefix: str, a_tpl: str, b_tpl: str):
    if prefix == "amazon":
        A, B = BEAUTY_ARM.get(a_tpl), BEAUTY_ARM.get(b_tpl)
        if A is None or B is None:
            return None
        ra, rb = beauty_rows(A), beauty_rows(B)
        keys = sorted(set(ra) & set(rb))
        va = {k: metrics_of(ra[k][1]) for k in keys}
        vb = {k: metrics_of(rb[k][1]) for k in keys}
    else:
        A, B = cat_rows(prefix, a_tpl.format(p=prefix)), cat_rows(prefix, b_tpl.format(p=prefix))
        if A is None or B is None:
            return None
        # collapse to one value per purchase first: a per-intent arm has several rows per purchase
        ga = {m: A.groupby("key")[m].mean() for m in M}
        gb = {m: B.groupby("key")[m].mean() for m in M}
        keys = ga["ndcg10"].index.intersection(gb["ndcg10"].index)
        va = {k: {m: ga[m][k] for m in M} for k in keys}
        vb = {k: {m: gb[m][k] for m in M} for k in keys}
    if not len(keys):
        return None
    out = {}
    for m in M:
        d = np.array([va[k][m] - vb[k][m] for k in keys])
        rng = np.random.default_rng(0)
        bs = d[rng.integers(0, d.size, (BOOT, d.size))].mean(axis=1)
        p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        out[m] = (float(d.mean()), float(p))
    out["n"] = len(keys)
    return out


def stars(p: float) -> str:
    return r"$^{***}$" if p < 0.001 else r"$^{**}$" if p < 0.01 else r"$^{*}$" if p < 0.05 else ""


def num(x: float) -> str:
    return f"{x:.4f}"


def signed(x: float) -> str:
    return (r"$-$" + f"{abs(x):.4f}") if x < 0 else "+" + f"{x:.4f}"


def main() -> None:
    L = [r"\begin{table*}[t]",
         r"\caption{Generalisation over five sequential recommendation datasets, all four metrics. "
         r"Rows are MACRO over the four behavioral intents under the oracle-routing protocol of "
         r"Table~\ref{tab:beauty}. Beauty is the source of the transferred policy, so its transfer "
         r"row is not defined.}",
         r"\label{tab:generalisation}", r"\begin{center}", r"\footnotesize",
         r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lccccc}", r"\toprule",
         r"& Beauty & Video Games & Clothing & Sports & Steam \\", r"\midrule",
         r"Interactions            & 6.6M & 0.8M & 23.1M & 3.5M & 4.7M \\",
         r"Retrieval pool          & 43{,}982 & 25{,}612 & 43{,}982 & 43{,}982 & 15{,}130 \\",
         r"Document length (chars) & 1{,}102 & 1{,}100 & 1{,}100 & 1{,}100 & 206 \\"]
    for m in M:
        L += [r"\midrule", r"\multicolumn{6}{l}{\textit{" + LABEL[m] + r"}} \\"]
        for tpl, desc in ARMS:
            cells = []
            for p, _ in DS:
                v = absolute(p, tpl)
                cells.append(num(v[m]) if v else "n/a")
            L.append(f"{desc} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table*}", "", ""]

    COMPS = [(r"$\Delta$ decomposition, base model", "base_perintent", "base_single"),
             (r"$\Delta$ decomposition, after training", "{p}trained_perintent",
              "{p}trained_single"),
             (r"$\Delta$ transfer over the base model", "beautytrained_perintent",
              "base_perintent"),
             (r"$\Delta$ in-domain training over transfer", "{p}trained_perintent",
              "beautytrained_perintent")]
    L += [r"\begin{table*}[t]",
          r"\caption{Difference rows for Table~\ref{tab:generalisation}. Paired bootstrap over the "
          r"purchases scored by both arms, $10{,}000$ resamples, $n \approx 2{,}000$ per cell. "
          r"Per-intent arms are collapsed to one value per purchase before pairing. "
          r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}",
          r"\label{tab:generalisation-deltas}", r"\begin{center}", r"\footnotesize",
          r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lccccc}", r"\toprule",
          r"& Beauty & Video Games & Clothing & Sports & Steam \\"]
    for name, a, b in COMPS:
        L += [r"\midrule", r"\multicolumn{6}{l}{\textit{" + name + r"}} \\"]
        for m in M:
            cells = []
            for p, _ in DS:
                r = delta(p, a, b)
                cells.append(signed(r[m][0]) + stars(r[m][1]) if r else "n/a")
            L.append(f"\\quad {LABEL[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table*}"]

    out = ROOT / "paper/generalisation_tables.tex"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
