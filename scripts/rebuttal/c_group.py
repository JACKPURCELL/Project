"""C group — measure structural dilution directly instead of inferring it from outcomes.

C1 query-embedding geometry · C2 retrieved-list overlap · C3 dominant-intent attribution ·
C4 target-rank distribution shift. All of it reads the §0 artefacts; nothing here touches a GPU.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import fusion as F

OUT = F.ROOT / "results/rebuttal/C_dilution"


def rbo(a: list, b: list, p: float = 0.9) -> float:
    """Rank-Biased Overlap, extrapolated (Webber et al. 2010).

    More sensitive than Jaccard at the head, which is the part of the list that decides NDCG@10.
    """
    if not a or not b:
        return 0.0
    sa, sb = set(), set()
    s, k = 0.0, min(len(a), len(b))
    agree = 0
    for d in range(k):
        sa.add(a[d])
        sb.add(b[d])
        agree = len(sa & sb)
        s += (agree / (d + 1)) * (p ** d)
    return float((1 - p) * s + (agree / k) * (p ** k))


def lane_matrix(arm: F.Arm, rows, intents):
    """(n_rows, m, dim) lane-query embeddings, NaN where a lane failed to parse."""
    M = np.full((len(rows), len(intents), arm.qemb.shape[1]), np.nan, dtype=np.float32)
    for i, key in enumerate(rows):
        lanes = arm.by_row.get(key, {})
        for j, it in enumerate(intents):
            n = lanes.get(it)
            if n is not None and arm.recs[n]["parsed"]:
                M[i, j] = arm.qemb[n]
    return M


def cos(a, b):
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    return np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--bestof2", default="",
                    help="second INTENT-Q dump; the INTENT-Q arm then holds, per lane, whichever "
                         "pass ranked a target higher, as Tables 2-4 report")
    args = ap.parse_args()
    task = args.task
    intents = C.TASKS[task]["intents"]
    outdir = OUT / task
    outdir.mkdir(parents=True, exist_ok=True)

    arms = {n: F.Arm(task, n) for n in ("intentq", "base_perintent", "single_trained", "b2_t10_s0")
            if (F.RAW / f"{task}__{n}.jsonl").exists()}
    if "intentq" not in arms:
        raise SystemExit(f"no INTENT-Q dump for {task}")
    if args.bestof2:
        arms["intentq"] = F.best_of_two(arms["intentq"], F.Arm(task, args.bestof2))
    rows = arms["intentq"].rows
    gold = np.asarray([g for _, g in rows])
    csv = []
    L = [f"# C group — direct measurement of structural dilution: {task}", "",
         f"- {len(rows)} (sample, gold-intent) rows from the §0 artefacts. Offline throughout.", ""]

    # ---------------------------------------------------------------- C1 geometry
    L += ["## C1 — query-embedding geometry", "",
          "Cosine **distance** (1 - cos) between the m lane queries of the same sample. If "
          "decomposition does anything geometrically, training should push the lanes apart.", ""]
    multi = {n: a for n, a in arms.items() if len(a.lanes) > 1}
    mats = {n: lane_matrix(a, rows, intents) for n, a in multi.items()}
    mp_rows = {}
    for n, M in mats.items():
        d = []
        for i in range(len(rows)):
            v = [1.0 - float(cos(M[i, x], M[i, y]))
                 for x, y in itertools.combinations(range(len(intents)), 2)
                 if not (np.isnan(M[i, x]).any() or np.isnan(M[i, y]).any())]
            d.append(np.mean(v) if v else np.nan)
        mp_rows[n] = np.asarray(d)
    L += ["| arm | mean pairwise cosine distance [95% CI] | n |", "|---|---|---|"]
    for n, d in mp_rows.items():
        v = d[~np.isnan(d)]
        mu, lo, hi = F.mean_ci(v, args.boot)
        L.append(f"| {n} | {mu:.4f} [{lo:.4f}, {hi:.4f}] | {len(v)} |")
        csv.append(dict(exp="C1", metric="mean_pairwise_cos_dist", arm=n, value=mu, lo=lo, hi=hi, n=len(v)))
    if "intentq" in mp_rows and "base_perintent" in mp_rows:
        m = ~(np.isnan(mp_rows["intentq"]) | np.isnan(mp_rows["base_perintent"]))
        b = F.paired_bootstrap(mp_rows["intentq"][m], mp_rows["base_perintent"][m], args.boot)
        L += ["", f"**INTENT-Q − base per-intent: {b['diff']:+.4f} [{b['ci_lo']:+.4f}, "
                  f"{b['ci_hi']:+.4f}], p={b['p']:.4f}** ({b['up']} up / {b['down']} down / "
                  f"{b['tied']} tied of {b['n']}).", ""]
        csv.append(dict(exp="C1", metric="intentq_minus_base", arm="paired", value=b["diff"],
                        lo=b["ci_lo"], hi=b["ci_hi"], p=b["p"], n=b["n"]))

    # pairwise distance heat map data
    for n, M in mats.items():
        H = np.full((len(intents), len(intents)), np.nan)
        for x, y in itertools.combinations(range(len(intents)), 2):
            ok = ~(np.isnan(M[:, x]).any(1) | np.isnan(M[:, y]).any(1))
            H[x, y] = H[y, x] = 1.0 - float(np.mean(cos(M[ok, x], M[ok, y])))
        np.fill_diagonal(H, 0.0)
        pd.DataFrame(H, index=intents, columns=intents).to_csv(outdir / f"C1_heatmap_{n}.csv")
        L += [f"### Pairwise lane distance — {n}", "",
              "| | " + " | ".join(intents) + " |", "|---" * (len(intents) + 1) + "|"]
        for x, it in enumerate(intents):
            L.append(f"| {it} | " + " | ".join(f"{H[x,y]:.3f}" for y in range(len(intents))) + " |")
        L.append("")

    # lane vs single-query similarity
    if "single_trained" in arms:
        sq = arms["single_trained"]
        for n, M in mats.items():
            sims = {it: [] for it in intents}
            for i, key in enumerate(rows):
                s = sq.by_row.get(key, {}).get("single")
                if s is None or not sq.recs[s]["parsed"]:
                    continue
                for j, it in enumerate(intents):
                    if not np.isnan(M[i, j]).any():
                        sims[it].append(float(cos(M[i, j], sq.qemb[s])))
            L += [f"### Cosine similarity of each lane to the trained single-query arm — {n}", "",
                  "| lane | cos to single-query | n |", "|---|---|---|"]
            for it in intents:
                if sims[it]:
                    L.append(f"| {it} | {np.mean(sims[it]):.4f} | {len(sims[it])} |")
                    csv.append(dict(exp="C1", metric=f"cos_to_single/{n}", arm=it,
                                    value=float(np.mean(sims[it])), n=len(sims[it])))
            L.append("")

    # ---------------------------------------------------------------- C2 list overlap
    L += ["## C2 — overlap of what the lanes actually retrieve", "",
          "Jaccard of the top-k id sets and RBO(p=0.9) over the ranked prefixes, averaged over "
          "lane pairs within a sample. Low overlap = the lanes are reading different regions of "
          "the catalogue rather than resampling one.", "",
          "| arm | Jaccard@10 | Jaccard@100 | RBO@100 (p=0.9) | n |", "|---|---|---|---|---|"]
    for n, a in multi.items():
        j10, j100, r100 = [], [], []
        for key in rows:
            lanes = a.by_row.get(key, {})
            ls = [a.ranked(v, 100)[0].tolist() for _, v in sorted(lanes.items())]
            ls = [x for x in ls if x]
            if len(ls) < 2:
                continue
            for x, y in itertools.combinations(ls, 2):
                sx10, sy10 = set(x[:10]), set(y[:10])
                sx, sy = set(x), set(y)
                j10.append(len(sx10 & sy10) / max(1, len(sx10 | sy10)))
                j100.append(len(sx & sy) / max(1, len(sx | sy)))
                r100.append(rbo(x, y, 0.9))
        if j10:
            L.append(f"| {n} | {np.mean(j10):.4f} | {np.mean(j100):.4f} | {np.mean(r100):.4f} | {len(j10)} |")
            csv.append(dict(exp="C2", arm=n, jaccard10=float(np.mean(j10)),
                            jaccard100=float(np.mean(j100)), rbo100=float(np.mean(r100)), n=len(j10)))
    L.append("")

    # ---------------------------------------------------------------- C3 attribution
    if "single_trained" in arms and "intentq" in mats:
        L += ["## C3 — which lane does the single query actually sit on", "",
              "For each sample, the lane whose query embedding is closest to the trained "
              "single-query embedding. If one direction dominates the neighbourhood, this "
              "distribution is skewed rather than uniform — the first direct test of "
              "\"the dominant intent controls the neighbourhood\".", ""]
        for n, M in mats.items():
            sq = arms["single_trained"]
            near = []
            for i, key in enumerate(rows):
                s = sq.by_row.get(key, {}).get("single")
                if s is None or not sq.recs[s]["parsed"]:
                    continue
                sims = [float(cos(M[i, j], sq.qemb[s])) if not np.isnan(M[i, j]).any() else -9
                        for j in range(len(intents))]
                near.append(intents[int(np.argmax(sims))])
            near = np.asarray(near)
            L += [f"### {n}", "", "| lane | share of samples nearest to it |", "|---|---|"]
            for it in intents:
                L.append(f"| {it} | {100*np.mean(near == it):.1f}% |")
                csv.append(dict(exp="C3", arm=n, lane=it, share_pct=100 * float(np.mean(near == it))))
            L += ["", f"(uniform would be {100/len(intents):.1f}% each; n={len(near)})", ""]

    # ---------------------------------------------------------------- C4 rank shift
    L += ["## C4 — where the target sits, before and after training", "",
          "Global rank of the target in **the gold lane's own list** (this row is oracle-routed "
          "on purpose: it asks what training did to that lane, not what an end-to-end system "
          "delivers). Lower is better.", "",
          "| gold intent | arm | median rank | p25 | p75 | share in top-10 | share in top-100 | n |",
          "|---|---|---|---|---|---|---|---|"]
    for it in intents:
        for n in ("base_perintent", "intentq"):
            if n not in arms:
                continue
            a = arms[n]
            rr = []
            for key in rows:
                if key[1] != it:
                    continue
                m = a.by_row.get(key, {}).get(it)
                if m is None:
                    continue
                g = a.recs[m]["target_global_ranks"]
                if g:
                    rr.append(min(g))
            if rr:
                rr = np.asarray(rr, dtype=float)
                L.append(f"| {it} | {n} | {np.median(rr):.0f} | {np.percentile(rr,25):.0f} | "
                         f"{np.percentile(rr,75):.0f} | {100*np.mean(rr<=10):.1f}% | "
                         f"{100*np.mean(rr<=100):.1f}% | {len(rr)} |")
                csv.append(dict(exp="C4", lane=it, arm=n, median=float(np.median(rr)),
                                p25=float(np.percentile(rr, 25)), p75=float(np.percentile(rr, 75)),
                                top10_pct=100 * float(np.mean(rr <= 10)),
                                top100_pct=100 * float(np.mean(rr <= 100)), n=len(rr)))
    L.append("")

    pd.DataFrame(csv).to_csv(outdir / "table.csv", index=False)
    (outdir / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {outdir}/table.md and table.csv")


if __name__ == "__main__":
    main()
