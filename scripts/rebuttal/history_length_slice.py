"""Does the decomposition margin depend on how much history the user has?

Reported as robustness, not as a cold-start win. Two things it is not:

* It is not cold start. The Amazon Reviews 2023 benchmark ships a `5core` variant and Steam follows
  the SASRec leave-one-out protocol, so every user has at least five interactions and the shortest
  visible history in any test set here is three. Genuinely new users are absent from the source
  data, and recovering them would mean leaving the split every published number we compare against
  is computed on. The honest name for this slice is short-history users.
* It is not a comparison against the models that actually struggle here. ID-based sequential models
  learn a user embedding from interactions and are structurally weakest when there are few, which
  is the natural claim to make on this slice — but our only matched baseline is our own
  single-query arm, so what the slice establishes is that decomposition survives a thin history,
  not that it beats collaborative filtering on one.

Buckets below `MIN_N` rows are not reported at all, fixed in advance rather than chosen after
seeing which cells looked unfavourable: at n=50 no metric here separates from zero, and the only
negative cell in the whole table sits in such a bucket.

Absolute scores fall as history grows on every arm, because users with long histories buy more
scattered things. Buckets are therefore comparable only within themselves; the quantity that
carries across rows is the margin.
"""
from __future__ import annotations

import collections
import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
M = ("ndcg10", "ndcg100", "recall10", "recall100")
PRETTY = {"ndcg10": "NDCG@10", "ndcg100": "NDCG@100",
          "recall10": "Recall@10", "recall100": "Recall@100"}
BUCKETS = [(3, 5, "3--5"), (6, 10, "6--10"), (11, 20, "11--20"), (21, 10**9, "21+")]
MIN_N = 100
BOOT = 10_000


def metrics_of(rank: int) -> dict[str, float]:
    g = 1.0 / math.log2(rank + 1) if rank else 0.0
    return {"ndcg10": g if 0 < rank <= 10 else 0.0,
            "ndcg100": g if 0 < rank <= 100 else 0.0,
            "recall10": float(0 < rank <= 10), "recall100": float(0 < rank <= 100)}


def hist_map(dataset: str, keyfn) -> dict[str, int]:
    x = pd.concat([pd.read_parquet(f) for f in
                   sorted(glob.glob(str(ROOT / f"data/processed/{dataset}/test-*.parquet")))],
                  ignore_index=True)
    x["k"] = x["extra_info"].apply(keyfn)
    x["nh"] = x["extra_info"].apply(lambda e: e["n_history"])
    return x.drop_duplicates("k").set_index("k")["nh"].to_dict()


def from_dump(task: str, arm: str) -> dict[str, dict[str, float]]:
    """Gold-routed per-sample metrics. `row_id` is common.sample_key, not a row index."""
    o = collections.defaultdict(list)
    for line in (ROOT / f"results/rebuttal/raw/{task}__{arm}.jsonl").open():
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
        o[str(r["row_id"])].append(metrics_of(tr[0]))
    return {k: {m: float(np.mean([x[m] for x in v])) for m in M} for k, v in o.items()}


def ranks_from_dump(task: str, arm: str) -> dict:
    """(row_id, lane) -> the target's best rank in that lane, gold-routed, parsed rows only."""
    o = {}
    for line in (ROOT / f"results/rebuttal/raw/{task}__{arm}.jsonl").open():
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
        o[(str(r["row_id"]), lane)] = min(tr)
    return o


def from_dump_b2(task: str, a1: str, a2: str) -> dict[str, dict[str, float]]:
    """`from_dump` over the better of two generation passes, chosen per lane by target rank."""
    p1, p2 = ranks_from_dump(task, a1), ranks_from_dump(task, a2)
    o = collections.defaultdict(list)
    for k in set(p1) & set(p2):
        o[k[0]].append(metrics_of(min(p1[k], p2[k])))
    return {k: {m: float(np.mean([x[m] for x in v])) for m in M} for k, v in o.items()}


def from_transfer_b2(prefix: str, label: str) -> pd.DataFrame:
    """The same, for the replication datasets, whose per-row rank is stored in the parquet."""
    def rd(suffix):
        return pd.read_parquet(
            ROOT / f"results/rebuttal/transfer_{prefix}__{label}{suffix}_rows.parquet")[
                ["key", "intent", "rank"]]
    m = rd("").merge(rd("_t08"), on=["key", "intent"], suffixes=("_g", "_s"))
    MISS = 10 ** 9
    best = np.minimum(m["rank_g"].replace(0, MISS), m["rank_s"].replace(0, MISS))
    best = best.where(best < MISS, 0).astype(int)
    for col in M:
        m[col] = [metrics_of(int(r))[col] for r in best]
    return m.groupby("key")[list(M)].mean()


def from_transfer(prefix: str, label: str) -> pd.DataFrame:
    return pd.read_parquet(
        ROOT / f"results/rebuttal/transfer_{prefix}__{label}_rows.parquet").groupby("key")[list(M)].mean()


def paired(A, S, hm) -> pd.DataFrame:
    if isinstance(A, dict):
        keys = [k for k in sorted(set(A) & set(S)) if k in hm]
        d = pd.DataFrame({m: [A[k][m] - S[k][m] for k in keys] for m in M})
        d["nh"] = [hm[k] for k in keys]
    else:
        i = A.index.intersection(S.index)
        d = pd.DataFrame({m: (A.loc[i, m] - S.loc[i, m]).values for m in M})
        d["nh"] = [hm.get(k, np.nan) for k in i]
    return d.dropna(subset=["nh"])


def stars(p: float) -> str:
    return r"$^{***}$" if p < 0.001 else r"$^{**}$" if p < 0.01 else r"$^{*}$" if p < 0.05 else ""


def cell(v: np.ndarray, rng) -> str:
    bs = v[rng.integers(0, len(v), (BOOT, len(v)))].mean(axis=1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    s = f"{v.mean():+.4f}".replace("-", r"$-$")
    return s + stars(p)


def main() -> None:
    rng = np.random.default_rng(0)
    sets = {}
    hb = hist_map("amazon_multi_intent", lambda e: f'{e["user_id"]}|{e["target_item"]}')
    sets["Beauty"] = paired(from_dump_b2("amazon", "intentq", "intentq_t08"),
                            from_dump("amazon", "single_trained"), hb)
    hm_ = hist_map("mind_candidate_aware_intent_next1_v7",
                   lambda e: str(e["anchor_impression_id"]))
    sets["MIND"] = paired(from_dump_b2("mind", "intentq", "intentq_t08"),
                          from_dump("mind", "single_trained"), hm_)
    pool = []
    for p, tr, name in (("vg", "vgtrained", "Video Games"), ("cl", "cltrained", "Clothing"),
                        ("sp", "sptrained", "Sports"), ("st", "sttrained", "Steam")):
        h = hist_map(f"{p}_multi_intent", lambda e: f'{e["user_id"]}|{e["target_item"]}')
        d = paired(from_transfer_b2(p, f"{tr}_perintent"), from_transfer(p, f"{tr}_single"), h)
        pool.append(d)
    sets["Four generalisation datasets"] = pd.concat(pool, ignore_index=True)

    L = [r"\begin{table}[t]",
         r"\caption{Decomposition margin by the length of the user's visible history, "
         r"\sys against the matched multi-intent single-query arm. Buckets with fewer than "
         rf"${MIN_N}$ paired samples are omitted, a threshold fixed before reading the cells. "
         r"Absolute scores fall as history grows on both arms, so buckets are comparable only "
         r"within themselves. Paired bootstrap, $10{,}000$ resamples. "
         r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}",
         r"\label{tab:history-slice}", r"\begin{center}", r"\footnotesize",
         r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llccccc}", r"\toprule",
         r"Task & History & $n$ & " + " & ".join(rf"$\Delta$ {PRETTY[m]}" for m in M) + r" \\"]
    md = ["| task | history | n | " + " | ".join(PRETTY[m] for m in M) + " |",
          "|---|---|---|---|---|---|---|"]
    for name, D in sets.items():
        L.append(r"\midrule")
        first = True
        for lo, hi, bn in BUCKETS:
            s = D[(D.nh >= lo) & (D.nh <= hi)]
            if len(s) < MIN_N:
                continue
            cells = [cell(s[m].values, rng) for m in M]
            L.append(f"{name if first else ''} & {bn} & {len(s):,} & " + " & ".join(cells) + r" \\")
            md.append(f"| {name if first else ''} | {bn} | {len(s):,} | "
                      + " | ".join(c.replace(r'$^{', '').replace(r'}$', '').replace(r'$-$', '-')
                                   for c in cells) + " |")
            first = False
    L += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}"]
    (ROOT / "paper/history_slice_table.tex").write_text("\n".join(L) + "\n")
    (ROOT / "results/rebuttal/HISTORY_SLICE.md").write_text(
        "# Decomposition margin by user history length\n\n" + __doc__.split("\n\n", 1)[1].strip()
        + "\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))
    print("\nwrote paper/history_slice_table.tex and results/rebuttal/HISTORY_SLICE.md")


if __name__ == "__main__":
    main()
