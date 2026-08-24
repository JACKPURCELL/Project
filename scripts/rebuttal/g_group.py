"""G3 (adaptive-gating upper bound) and G5 (diversity / coverage / popularity bias).

Both are offline reads of the §0 artefacts, and both are cheap answers to expensive-sounding
reviewer questions:

* G3 asks what a gate *could* buy before anyone trains one. If two lanes retain most of the
  fused metric, the deployment-cost objection is largely answered by a curve, not a model.
* G5 asks whether decomposition buys exposure diversity — a claim the paper never makes and
  which survives even if A1's accuracy result is flat.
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

OUT = F.ROOT / "results/rebuttal/G_gating_diversity"


def item_side_info(task: str):
    """(popularity rank percentile by item id, category by item id) — for G5."""
    pop: dict[str, float] = {}
    cat: dict[str, str] = {}
    if task == "amazon":
        inter = pd.read_parquet(F.ROOT / "data/processed/amazon_interactions.parquet",
                                columns=["item_id"])
        c = inter["item_id"].astype(str).value_counts()
        r = c.rank(pct=True)
        pop = dict(zip(r.index.tolist(), r.to_numpy().tolist()))
        meta = pd.read_parquet(F.ROOT / "data/processed/amazon_item_meta.parquet",
                               columns=["item_id", "cat_fine"])
        cat = dict(zip(meta["item_id"].astype(str), meta["cat_fine"].astype(str)))
    elif task == "esci":
        # No interaction log for ESCI, so "popularity" is how often a product is judged for any
        # query — the closest available proxy for catalogue prominence.
        rows = pd.read_parquet(F.ROOT / "data/processed/esci_esc_rows.parquet")
        pcol = next((c for c in rows.columns if "product_id" in c), None)
        if pcol:
            ser = rows[pcol].astype(str).value_counts().rank(pct=True)
            pop = dict(zip(ser.index.tolist(), ser.to_numpy().tolist()))
        meta = pd.read_parquet(F.ROOT / "data/processed/esci_item_meta.parquet",
                               columns=["product_id", "product_brand"])
        cat = dict(zip(meta["product_id"].astype(str), meta["product_brand"].astype(str)))
    elif task == "mind":
        b = pd.read_parquet(F.ROOT / "data/processed/behaviors.parquet", columns=["impressions"])
        from collections import Counter
        cnt = Counter()
        for s in b["impressions"].astype(str):
            for tok in s.split():
                nid, lab = tok.rsplit("-", 1)
                if lab == "1":
                    cnt[nid] += 1
        ser = pd.Series(cnt).rank(pct=True)
        pop = dict(zip(ser.index.tolist(), ser.to_numpy().tolist()))
        import sft_common
        cfg = sft_common.load_config()
        meta = pd.read_parquet(sft_common.ppath(cfg["paths"]["news_meta_parquet"]))
        cat = dict(zip(meta["news_id"].astype(str), meta["category"].astype(str)))
    return pop, cat


def gini(counts: np.ndarray) -> float:
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def entropy(labels: list[str]) -> float:
    if not labels:
        return 0.0
    _, c = np.unique(np.asarray(labels), return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--fusion", default="rrf60")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--bestof2", default="",
                    help="second INTENT-Q dump; each (row, lane) then uses whichever pass ranked a "
                         "target higher, which is the selection Tables 2-4 report")
    args = ap.parse_args()
    task, intents = args.task, C.TASKS[args.task]["intents"]
    outdir = OUT / task
    outdir.mkdir(parents=True, exist_ok=True)

    iq = F.Arm(task, "intentq")
    iq2 = F.Arm(task, args.bestof2) if args.bestof2 else None
    sq = F.Arm(task, "single_trained") if (F.RAW / f"{task}__single_trained.jsonl").exists() else None
    rows = iq.rows
    gold = np.asarray([g for _, g in rows])
    K = 4096 if iq.pool_task else 1000
    csv, L = [], [f"# G3 gating upper bound and G5 diversity: {task}", "",
                  f"- {len(rows)} rows, fusion `{args.fusion}`, offline from the §0 artefacts.", ""]

    # ---------------------------------------------------------------- shared per-row data
    def lane_src(key, name):
        """Which dump this (row, lane) is read from, and its record index there.

        With --bestof2 the pass whose lane ranked a target higher wins, which is the same per-lane
        selection Tables 2 and 3 report; without it this is always the greedy dump.
        """
        n1 = iq.by_row.get(key, {}).get(name)
        if iq2 is None or n1 is None:
            return iq, n1
        n2 = iq2.by_row.get(key, {}).get(name)
        if n2 is None:
            return iq, n1
        def best(arm, n):
            tr = [int(x) for x in (arm.recs[n].get("target_global_ranks") or []) if x]
            return min(tr) if tr else 10 ** 9
        return (iq, n1) if best(iq, n1) <= best(iq2, n2) else (iq2, n2)

    lane_lists, lane_conf, lane_ctxsim, targets = [], [], [], []
    for key in rows:
        lanes = iq.by_row.get(key, {})
        names = sorted(lanes)
        src = [lane_src(key, n) for n in names]
        ls = [a.ranked(n, K) for a, n in src]
        lane_lists.append((names, ls))
        lane_conf.append([float(s[0]) if len(s) else -9.0 for _, s in ls])
        if sq is not None:
            s = sq.by_row.get(key, {}).get("single")
            if s is not None and sq.recs[s]["parsed"]:
                e = sq.qemb[s].astype(np.float32)
                lane_ctxsim.append([float(a.qemb[n].astype(np.float32) @ e /
                                          max(1e-9, np.linalg.norm(a.qemb[n]) * np.linalg.norm(e)))
                                    for a, n in src])
            else:
                lane_ctxsim.append([0.0] * len(names))
        tids = F.observed_targets(iq, key[0])
        targets.append(iq.target_keys(0, list(tids)))

    def score_subset(i: int, pick: list[int]) -> float:
        names, ls = lane_lists[i]
        keys = targets[i]
        if not keys or not pick:
            return 0.0
        sub = [ls[j] for j in pick]
        fused = F.fuse(sub, args.fusion, K) if len(sub) > 1 else sub[0][0][:K]
        fb = iq.recs[next(iter(iq.by_row[rows[i]].values()))]["catalog_size"] + 1
        r = F.ranks_in(np.asarray(fused), keys, fb)
        return C.metrics_from_ranks(r, len(keys))["ndcg10"]

    m = len(intents)
    full = np.asarray([score_subset(i, list(range(len(lane_lists[i][0])))) for i in range(len(rows))])

    # ---------------------------------------------------------------- G3
    L += ["## G3 — what a lane gate could buy, before training one", "",
          f"Full fusion over all {m} lanes scores NDCG@10 = **{full.mean():.4f}** (pooled). Each "
          "policy below runs only k lanes per sample. `oracle-best-k` is an upper bound and is "
          "`# ORACLE — diagnostic only`; the rest are deployable rules.", "",
          "> The oracle row picks, per row, the lane subset that maximises **the test metric "
          "itself**. It is therefore optimistically biased — it maxes over noise as well as over "
          "signal — and no gate that cannot see the label can be guaranteed to reach it. Read it "
          "as *an upper bound on the headroom*, not as an achievable target.", "",
          "| policy | k | NDCG@10 | % of full fusion retained | avg lanes |", "|---|---|---|---|---|"]

    def report(policy: str, k: int, vals: np.ndarray, avg_lanes: float):
        L.append(f"| {policy} | {k} | {vals.mean():.4f} | {100*vals.mean()/max(1e-9,full.mean()):.1f}% "
                 f"| {avg_lanes:.2f} |")
        csv.append(dict(exp="G3", policy=policy, k=k, ndcg10=float(vals.mean()),
                        retained_pct=100 * float(vals.mean()) / max(1e-9, full.mean()),
                        avg_lanes=avg_lanes))

    rng = np.random.default_rng(0)
    for k in range(1, m + 1):
        if k == m:
            report("all lanes", k, full, float(m))
            continue
        # oracle upper bound
        best = np.zeros(len(rows))
        for i in range(len(rows)):
            n_l = len(lane_lists[i][0])
            best[i] = max(score_subset(i, list(c))
                          for c in itertools.combinations(range(n_l), min(k, n_l)))
        report("oracle-best-k (upper bound)", k, best, float(k))
        # confidence: top-k lanes by their best retrieval score
        v = np.asarray([score_subset(i, list(np.argsort(-np.asarray(lane_conf[i]))[:k]))
                        for i in range(len(rows))])
        report("top-k by max retrieval score", k, v, float(k))
        # closeness to the single-query direction
        if lane_ctxsim:
            v = np.asarray([score_subset(i, list(np.argsort(-np.asarray(lane_ctxsim[i]))[:k]))
                            for i in range(len(rows))])
            report("top-k by similarity to single-query", k, v, float(k))
        # a fixed policy: always the k most frequent intents in the training distribution
        order = [i for i, _ in sorted(((j, -(C.TASKS[task]["nat_freq"] or {}).get(it, 0))
                                       for j, it in enumerate(intents)), key=lambda t: t[1])]
        v = np.asarray([score_subset(i, [j for j in order[:k] if j < len(lane_lists[i][0])])
                        for i in range(len(rows))])
        report("fixed: k most frequent intents", k, v, float(k))
        v = np.asarray([score_subset(i, list(rng.choice(len(lane_lists[i][0]),
                                                        size=min(k, len(lane_lists[i][0])),
                                                        replace=False)))
                        for i in range(len(rows))])
        report("random k lanes", k, v, float(k))
    L.append("")

    # ---------------------------------------------------------------- G5
    pop, cat = item_side_info(task)
    ids = None if iq.pool_task else iq.cat_ids

    def top10_items(arm: F.Arm, fusion: str | None):
        out = []
        for key in rows:
            lanes = arm.by_row.get(key, {})
            if not lanes:
                out.append([])
                continue
            if arm is iq:
                ls = [a.ranked(n, K) for a, n in (lane_src(key, nm) for nm in sorted(lanes))]
            else:
                ls = [arm.ranked(n, K) for _, n in sorted(lanes.items())]
            ls = [x for x in ls if len(x[0])]
            if not ls:
                out.append([])
                continue
            fused = F.fuse(ls, fusion or "rrf60", K) if len(ls) > 1 else ls[0][0][:K]
            top = fused[:10]
            out.append([str(x) for x in top] if arm.pool_task
                       else [ids[int(x)] for x in top])
        return out

    L += ["## G5 — exposure diversity, coverage and popularity bias of the final top-10", "",
          "Computed on the fused list each arm actually returns, so it is a property of the "
          "deployed system rather than of a lane.", "",
          "| arm | unique items in all top-10s | coverage of the reachable universe | "
          "mean popularity pct | Gini of exposure | category entropy (bits) |",
          "|---|---|---|---|---|---|"]
    # Coverage needs the right denominator. For a catalogue task that is the catalogue. For MIND,
    # retrieval happens inside a per-impression pool, so the reachable universe is the union of the
    # pools actually ranked — using one row's pool size gave a nonsensical 5,297%.
    if iq.pool_task:
        universe = set()
        for key in rows:
            n = next(iter(iq.by_row[key].values()))
            universe.update(iq.recs[n].get("pool_ranked") or [])
        cat_size = len(universe)
    else:
        cat_size = len(ids)
    # The *base* single-query arm is included because on Beauty the trained one is degenerate
    # (E1: 0.0107, indistinguishable from no generation). A diversity comparison against a broken
    # arm would flatter INTENT-Q for the wrong reason.
    bq = (F.Arm(task, "base_single") if (F.RAW / f"{task}__base_single.jsonl").exists() else None)
    for label, arm, fu in [("base single-query", bq, None),
                           ("trained single-query", sq, None), ("INTENT-Q", iq, args.fusion)]:
        if arm is None:
            continue
        tops = top10_items(arm, fu)
        flat = [x for t in tops for x in t]
        from collections import Counter
        c = Counter(flat)
        uniq = len(c)
        popv = [pop[x] for x in flat if x in pop]
        cats = [cat[x] for x in flat if x in cat]
        L.append(f"| {label} | {uniq:,} | {100*uniq/max(1,cat_size):.2f}% | "
                 f"{np.mean(popv) if popv else float('nan'):.3f} | {gini(np.asarray(list(c.values()))):.3f} | "
                 f"{entropy(cats):.2f} |")
        csv.append(dict(exp="G5", arm=label, unique_items=uniq,
                        coverage_pct=100 * uniq / max(1, cat_size),
                        mean_pop_pct=float(np.mean(popv)) if popv else None,
                        gini=gini(np.asarray(list(c.values()))), cat_entropy=entropy(cats)))
    L += ["", "Popularity percentile is over items that appear in the interaction log at all "
              "(1.00 = most-purchased/clicked). Gini is over how often each item is shown across "
              "the whole test set: higher = exposure concentrated on fewer items.", ""]

    pd.DataFrame(csv).to_csv(outdir / "table.csv", index=False)
    (outdir / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {outdir}/table.md and table.csv")


if __name__ == "__main__":
    main()
