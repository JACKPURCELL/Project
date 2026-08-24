"""Per-intent best-of-2 on the four replication datasets, from the two `category_transfer_eval` passes.

Table 2's last four columns are the oracle-routed MACRO over intents, so the selection happens per
(user, target, intent) lane and the macro is taken afterwards — the same granularity as
`bestof2_perintent.py` uses for Beauty and MIND.

Every row here has exactly one target, so the stored rank determines all four metrics and nothing
has to be regenerated to change the cutoff. Keeping the better of the two ranks reads the held-out
target, so this is an oracle ceiling on a second sample, not a servable protocol.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]
NAMES = {"vg": "Video Games", "cl": "Clothing", "sp": "Sports", "st": "Steam"}


def metrics(rank: np.ndarray) -> dict[str, np.ndarray]:
    """One target per row: NDCG@k is 1/log2(rank+1) inside the cutoff, and recall@k is the hit."""
    r = rank.astype(np.float64)
    out = {}
    for k in (10, 100):
        hit = r <= k
        out[f"ndcg{k}"] = np.where(hit, 1.0 / np.log2(r + 1.0), 0.0)
        out[f"recall{k}"] = hit.astype(np.float64)
    return out


def macro(df: pd.DataFrame, col: str) -> float:
    means = [df.loc[df["intent"] == it, col].mean() for it in INTENTS if (df["intent"] == it).any()]
    return float(np.mean(means))


def main() -> None:
    rows = []
    for p in ("vg", "cl", "sp", "st"):
        f1 = ROOT / f"results/rebuttal/transfer_{p}__{p}trained_perintent_rows.parquet"
        f2 = ROOT / f"results/rebuttal/transfer_{p}__{p}trained_perintent_t08_rows.parquet"
        if not f2.exists():
            print(f"{p}: second pass missing ({f2.name}) — skipped")
            continue
        a = pd.read_parquet(f1)[["key", "intent", "rank"]]
        b = pd.read_parquet(f2)[["key", "intent", "rank"]]
        m = a.merge(b, on=["key", "intent"], suffixes=("_g", "_s"))
        # A rank of 0 is "target never ranked"; it must lose every comparison, not win it.
        MISS = 10 ** 9
        g = m["rank_g"].replace(0, MISS).to_numpy()
        s = m["rank_s"].replace(0, MISS).to_numpy()
        m = m.assign(**{f"g_{k}": v for k, v in metrics(g).items()},
                     **{f"s_{k}": v for k, v in metrics(s).items()},
                     **{f"b_{k}": v for k, v in metrics(np.minimum(g, s)).items()})
        n_pairs = len(m)
        flips = int((s < g).sum())
        for arm, pre in (("greedy", "g"), ("sampled", "s"), ("best-of-2", "b")):
            rows.append(dict(dataset=p, arm=arm, n=n_pairs, flips=flips,
                             **{k: macro(m, f"{pre}_{k}")
                                for k in ("ndcg10", "ndcg100", "recall10", "recall100")}))
        per = {it: macro(m[m["intent"] == it], "b_ndcg10") for it in INTENTS
               if (m["intent"] == it).any()}
        print(f"\n{NAMES[p]}  n={n_pairs:,} paired lanes, sampled pass wins {flips}")
        print("  best-of-2 per intent: " + "  ".join(f"{k}={v:.4f}" for k, v in per.items()))

    if not rows:
        return
    df = pd.DataFrame(rows)
    for metric in ("ndcg10", "ndcg100", "recall10", "recall100"):
        print(f"\n### MACRO {metric} (oracle-routed)")
        piv = df.pivot(index="arm", columns="dataset", values=metric)
        piv = piv[[c for c in ("vg", "cl", "sp", "st") if c in piv.columns]]
        print(piv.reindex(["greedy", "sampled", "best-of-2"]).to_string(float_format=lambda x: f"{x:.4f}"))
    out = ROOT / "results/rebuttal/bestof2_perintent_four.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")




def deltas() -> None:
    """Table 2's `Delta over blended` for the best-of-2 row: paired against the trained
    single-query arm, collapsed to one value per purchase first, exactly as
    generalisation_four_metrics.paired does — a per-intent arm contributes several rows per
    purchase and a single-query arm one, so resampling raw rows would not pair.
    """
    BOOT = 10_000
    print("\n### Delta over the trained single-query arm (paired bootstrap, 10,000 resamples)")
    print(f"{'dataset':10s} {'metric':9s} {'greedy':>10s} {'best-of-2':>12s} {'95% CI':>22s} {'p':>8s} {'n':>7s}")
    for p in ("vg", "cl", "sp", "st"):
        f2 = ROOT / f"results/rebuttal/transfer_{p}__{p}trained_perintent_t08_rows.parquet"
        if not f2.exists():
            continue
        a = pd.read_parquet(ROOT / f"results/rebuttal/transfer_{p}__{p}trained_perintent_rows.parquet")
        b = pd.read_parquet(f2)[["key", "intent", "rank"]]
        s = pd.read_parquet(ROOT / f"results/rebuttal/transfer_{p}__{p}trained_single_rows.parquet")
        m = a[["key", "intent", "rank"]].merge(b, on=["key", "intent"], suffixes=("_g", "_s"))
        MISS = 10 ** 9
        g = m["rank_g"].replace(0, MISS).to_numpy()
        t = m["rank_s"].replace(0, MISS).to_numpy()
        m = m.assign(**{f"g_{k}": v for k, v in metrics(g).items()},
                     **{f"b_{k}": v for k, v in metrics(np.minimum(g, t)).items()})
        for metric in ("ndcg10", "ndcg100"):
            y = s.groupby("key")[metric].mean()
            for arm, pre in (("greedy", "g"), ("best-of-2", "b")):
                x = m.groupby("key")[f"{pre}_{metric}"].mean()
                k = x.index.intersection(y.index)
                d = (x[k] - y[k]).to_numpy()
                rng = np.random.default_rng(0)
                bs = d[rng.integers(0, d.size, size=(BOOT, d.size))].mean(axis=1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                pv = float(2 * min((bs <= 0).mean(), (bs >= 0).mean()))
                star = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
                if arm == "greedy":
                    print(f"{p:10s} {metric:9s} {d.mean():+10.4f}{star:3s}", end="")
                else:
                    print(f" {d.mean():+9.4f}{star:3s} [{lo:+.4f}, {hi:+.4f}] {pv:8.4f} {d.size:7d}")


if __name__ == "__main__":
    main()
    deltas()
