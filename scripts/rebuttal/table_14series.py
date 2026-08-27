"""The 2014-vintage Amazon replications at the cutoffs published sequential recommenders report.

Two protocols, kept apart because only one of them is externally comparable:

* **label-free fused** — four lanes generated from one context, fused into a single ranked list,
  scored against the purchase that actually happened, no intent label read anywhere. This is the
  protocol SASRec/BERT4Rec-style baselines use, so it is the one an external table may quote. It is
  reported on the full test set (`<p>_all`) and, separately, on the intent-rule-firing subset, since
  \\msec{app:steam} showed that restriction is worth roughly 20% on Steam.
* **oracle-routed per-intent** — each row routed to its gold lane. Internal only; no published
  baseline scores this way.

Every row here has one target, so the stored rank determines NDCG and Recall at any cutoff and
nothing is regenerated to add @5. best-of-2 keeps the better of the greedy and the temperature-0.8
pass per row (per lane, for the per-intent protocol), which reads the held-out target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("/home/ubuntu/Project")
RES = ROOT / "results/rebuttal"
KS = (5, 10)
INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]
MISS = 10 ** 9
FUSION = "rank_fused_rrf60"          # the strategy the main-text label-free table fixes

NAMES = {"b14": "Beauty (2014)", "s14": "Sports (2014)", "t14": "Toys (2014)"}
# prefix -> (greedy label, temperature-0.8 label) for the fused arm
FUSED = {"b14": ("b14trained_allfusion", "b14trained_allfusion_t08"),
         "s14": ("trained_allfusion", "trained_allfusion_t08"),
         "t14": ("trained_allfusion", "t14trained_allfusion_t08")}


def metrics(rank) -> dict[str, float]:
    r = np.where(np.asarray(rank, dtype=np.float64) <= 0, MISS, np.asarray(rank, dtype=np.float64))
    out = {}
    for k in KS:
        hit = r <= k
        out[f"N@{k}"] = float(np.mean(np.where(hit, 1.0 / np.log2(r + 1.0), 0.0)))
        out[f"R@{k}"] = float(np.mean(hit))
    return out


def rows(name: str) -> pd.DataFrame | None:
    p = RES / f"{name}_rows.parquet"
    return pd.read_parquet(p) if p.exists() else None


def fused_block(prefix: str, subset: str) -> list[dict]:
    """subset is '' for the rule-firing rows or '_all' for every test purchase."""
    g_lab, t_lab = FUSED[prefix]
    g = rows(f"fusion_{prefix}{subset}__{g_lab}")
    if g is None:
        return []
    out = [dict(dataset=NAMES[prefix], subset=subset or "rule-firing", arm="no generation",
                **metrics(g["rank_concat"])),
           dict(dataset=NAMES[prefix], subset=subset or "rule-firing", arm="single query",
                **metrics(g["rank_single"])),
           dict(dataset=NAMES[prefix], subset=subset or "rule-firing", arm="fused, greedy",
                **metrics(g[FUSION]))]
    t = rows(f"fusion_{prefix}{subset}__{t_lab}")
    if t is not None:
        m = g[["key", FUSION]].merge(t[["key", FUSION]], on="key", suffixes=("_g", "_s"))
        best = np.minimum(m[f"{FUSION}_g"].replace(0, MISS), m[f"{FUSION}_s"].replace(0, MISS))
        out.append(dict(dataset=NAMES[prefix], subset=subset or "rule-firing",
                        arm="fused, best-of-2", **metrics(best)))
    return out


def perintent_block(prefix: str, labels: list[str]) -> list[dict]:
    out = []
    for lab in labels:
        g = rows(f"transfer_{prefix}__{lab}")
        t = rows(f"transfer_{prefix}__{lab}_t08")
        if g is None:
            continue
        def macro(df, col):
            return float(np.mean([df.loc[df["intent"] == i, col].mean()
                                  for i in INTENTS if (df["intent"] == i).any()]))
        gm = g.assign(**metrics_cols(g["rank"]))
        rec = dict(dataset=NAMES[prefix], subset="oracle-routed",
                   arm=f"{lab.replace(prefix + '_', '')}, greedy")
        rec.update({m: macro(gm, m) for m in gm.columns if m.startswith(("N@", "R@"))})
        out.append(rec)
        if t is not None:
            m = g[["key", "intent", "rank"]].merge(t[["key", "intent", "rank"]],
                                                   on=["key", "intent"], suffixes=("_g", "_s"))
            best = np.minimum(m["rank_g"].replace(0, MISS), m["rank_s"].replace(0, MISS))
            bm = m.assign(**metrics_cols(best))
            rec = dict(dataset=NAMES[prefix], subset="oracle-routed",
                       arm=f"{lab.replace(prefix + '_', '')}, best-of-2")
            rec.update({mm: macro(bm, mm) for mm in bm.columns if mm.startswith(("N@", "R@"))})
            out.append(rec)
    return out


def metrics_cols(rank) -> dict[str, np.ndarray]:
    """Per-row metric columns, so a macro over intents can be taken afterwards."""
    r = np.where(np.asarray(rank, dtype=np.float64) <= 0, MISS, np.asarray(rank, dtype=np.float64))
    cols = {}
    for k in KS:
        hit = r <= k
        cols[f"N@{k}"] = np.where(hit, 1.0 / np.log2(r + 1.0), 0.0)
        cols[f"R@{k}"] = hit.astype(np.float64)
    return cols


def main() -> None:
    recs = []
    for p in ("b14", "s14", "t14"):
        recs += fused_block(p, "_all")
        recs += fused_block(p, "")
    PI = {"b14": ["b14_b14trained_perintent", "b14_trained_perintent"],
          "s14": ["s14_trained_perintent", "s14_b14transfer_perintent"],
          "t14": ["t14_trained_perintent", "t14_b14transfer_perintent"]}
    for p, labs in PI.items():
        recs += perintent_block(p, labs)
    df = pd.DataFrame(recs)
    cols = ["dataset", "subset", "arm", "N@5", "R@5", "N@10", "R@10"]
    df = df[cols]
    for sub in df["subset"].unique():
        print(f"\n### {sub}")
        s = df[df["subset"] == sub].drop(columns="subset")
        print(s.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    out = RES / "TABLE_14SERIES.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
