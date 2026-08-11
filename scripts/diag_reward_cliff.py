"""How hard does the NDCG@k truncation cliff bite on each dataset?

The reward is `ndcg_weight * NDCG@k + auc_weight * (1 - (rank-1)/(N-1))`. The second term is linear in
rank; the first is zero past rank k. So the total reward has a **jump discontinuity** at k of size
`ndcg_weight / log2(k+1)`, while a normal one-rank move is only worth `auc_weight / (N-1)`. The ratio
of those two is how many ranks the cliff is "worth", and it is the number that matters.

Two things vary a lot across the three datasets and pull in opposite directions:

  * pool size N: MIND ranks inside a ~42-item impression, ESCI against 205k products, Amazon 44k.
    A larger N makes each rank worth less, so the cliff is worth *more* ranks.
  * where the policy actually lands: the cliff only costs anything on rows near rank k. If the policy
    is far outside top-k on nearly every row (Amazon), the NDCG term is dead weight instead — its
    whole weight budget contributes no gradient at all.

Both are measured here from the cached trained generations. No training, no generation.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")


def rank_stats(ranks: np.ndarray, n_pool: float, k: int, w_ndcg: float, w_auc: float) -> dict:
    f = lambda r: 1.0 / math.log2(r + 1)
    cliff = w_ndcg * f(k)
    per_rank = w_auc / (n_pool - 1)
    live = float((ranks <= k).mean())
    near = float(((ranks >= max(1, k - int(0.3 * k))) & (ranks <= k + int(0.3 * k))).mean())
    # how much of the reward's spread does each term actually produce, on this rank distribution?
    r_ndcg = w_ndcg * np.where(ranks <= k, np.array([f(int(r)) for r in ranks]), 0.0)
    r_auc = w_auc * (1.0 - (ranks - 1) / (n_pool - 1))
    return {"k": k, "N": n_pool, "cliff": cliff, "per_rank": per_rank,
            "cliff_ranks": cliff / per_rank, "live": live, "near": near,
            "sd_ndcg": float(r_ndcg.std()), "sd_auc": float(r_auc.std()),
            "median_rank": float(np.median(ranks)),
            # NDCG@10 is the reported metric. As a *reward* it is zero on every row past rank 10,
            # so on those rows it contributes no spread within a rollout group and therefore no
            # gradient. This is the fraction where the eval metric can still discriminate at all.
            "top10": float((ranks <= 10).mean()), "ranks": ranks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/fusion/REWARD_cliff.md")
    args = ap.parse_args()
    from fusion_lab import unit

    out = {}

    # ---- MIND: candidate-aware, ranks inside the impression pool -------------------------------
    from explore_fusion_mind import INTENTS as MI
    from mind_qwen_embedding import EmbeddingClient as MC, NewsEmbeddingCache, query_input as mqi
    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(
        "data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet"))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    rng = np.random.default_rng(42)
    picks = [df[df._intent == it].loc[rng.choice(df[df._intent == it].index.to_numpy(),
             size=min(512, (df._intent == it).sum()), replace=False)] for it in MI]
    s = pd.concat(picks, ignore_index=True)
    gen = [json.loads(l)["q"] for l in open("reports/fusion/mind_queries_trained.jsonl") if l.strip()]
    cl, ce = MC(), NewsEmbeddingCache()
    uq = sorted({q for q in gen if q}); V = {}
    for i in range(0, len(uq), 64):
        ch = uq[i:i + 64]
        for t, e in zip(ch, cl.embed([mqi(t) for t in ch])):
            V[t] = unit(np.asarray(e, np.float32))
    R, NN = [], []
    for i in range(len(s)):
        g = s.iloc[i]["reward_model"]["ground_truth"]
        g = json.loads(g) if isinstance(g, str) else g
        ids, E = ce.get([str(x) for x in g["candidate_items"]])
        if not ids:
            continue
        E = unit(np.asarray(E, np.float32))
        tset = {str(x) for x in g["target_items"]} & set(ids)
        pos = [j for j, n in enumerate(ids) if n in tset]
        if not pos:
            continue
        v = V.get(gen[i])
        sc = E @ v if v is not None else np.zeros(len(ids), np.float32)
        R.append(int(np.count_nonzero(sc > sc[pos[0]]) + np.count_nonzero(sc == sc[pos[0]])))
        NN.append(len(ids))
    out["MIND"] = rank_stats(np.array(R), float(np.mean(NN)), 10, 0.6, 0.4)

    # ---- ESCI: full 205k catalog ----------------------------------------------------------------
    from esci_qwen_embedding import CatalogEmbeddings, EmbeddingClient as EC, query_input as eqi
    from explore_fusion_esci import INTENTS as EI
    d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(
        "data/processed/esci_multi_intent/test-*.parquet"))], ignore_index=True)
    qids = sorted(d["extra_info"].map(lambda v: v["query_id"]).unique().tolist())
    rng = np.random.default_rng(42)
    pick = set(rng.choice(qids, size=min(400, len(qids)), replace=False).tolist())
    sam = d[d["extra_info"].map(lambda v: v["query_id"] in pick)].reset_index(drop=True)
    q = [json.loads(l)["q"] for l in open("reports/fusion/esci_queries_trained.jsonl") if l.strip()]
    cat = CatalogEmbeddings()
    emb = unit(np.asarray(cat.embeddings, np.float32))
    cl = EC()
    uq = sorted({x for x in q if x}); V = {}
    for i in range(0, len(uq), 32):
        ch = uq[i:i + 32]
        for t, e in zip(ch, cl.embed([eqi(t) for t in ch])):
            V[t] = unit(np.asarray(e, np.float32))
    R = []
    for i in range(len(sam)):
        gt = json.loads(sam.iloc[i]["reward_model"]["ground_truth"])
        tg = cat.rows_for(gt["positives"])
        v = V.get(q[i])
        if len(tg) == 0 or v is None:
            continue
        sc = emb @ v
        R.append(int(np.count_nonzero(sc > sc[tg[0]]) + np.count_nonzero(sc == sc[tg[0]])))
    out["ESCI"] = rank_stats(np.array(R), float(emb.shape[0]), 500, 0.6, 0.4)

    # ---- Amazon Beauty: full catalog -------------------------------------------------------------
    from amazon_qwen_embedding import EmbeddingClient as AC, ProductEmbeddingCache, query_input as aqi
    from explore_fusion_amazon import INTENTS as AI
    d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(
        "data/processed/amazon_multi_intent/test-*.parquet"))], ignore_index=True)
    d["_intent"] = d["extra_info"].map(lambda v: v["intent"])
    rng = np.random.default_rng(42)
    picks = [d[d._intent == it].loc[rng.choice(d[d._intent == it].index.to_numpy(),
             size=min(512, (d._intent == it).sum()), replace=False)] for it in AI]
    sam = pd.concat(picks, ignore_index=True)
    q = [json.loads(l)["q"] for l in open("reports/fusion/amazon_queries_trained.jsonl") if l.strip()]
    pc = ProductEmbeddingCache()
    emb = unit(np.asarray(pc.embeddings, np.float32))
    cl = AC()
    uq = sorted({x for x in q if x}); V = {}
    for i in range(0, len(uq), 32):
        ch = uq[i:i + 32]
        for t, e in zip(ch, cl.embed([aqi(t) for t in ch])):
            V[t] = unit(np.asarray(e, np.float32))
    R = []
    for i in range(len(sam)):
        g = json.loads(sam.iloc[i]["reward_model"]["ground_truth"])
        ti = pc.target_index(str(g["target_item"]))
        v = V.get(q[i])
        if ti is None or v is None:
            continue
        sc = emb @ v
        R.append(int(np.count_nonzero(sc > sc[ti]) + np.count_nonzero(sc == sc[ti])))
    out["Amazon"] = rank_stats(np.array(R), float(emb.shape[0]), 500, 0.6, 0.4)

    L = ["# The NDCG@k cliff across the three datasets", "",
         "Reward = `0.6*NDCG@k + 0.4*(1-(rank-1)/(N-1))`. The cliff at rank k is worth",
         "`0.6/log2(k+1)`; one ordinary rank is worth `0.4/(N-1)`.", "",
         "| dataset | k | pool N | median rank | rows inside top-k | cliff | one rank | **cliff = how many ranks** |",
         "|---|---|---|---|---|---|---|---|"]
    for n, r in out.items():
        L.append(f"| **{n}** | {r['k']} | {r['N']:,.0f} | {r['median_rank']:,.0f} | {100*r['live']:.1f}% | "
                 f"{r['cliff']:.4f} | {r['per_rank']:.2e} | **{r['cliff_ranks']:,.0f}** |")
    np.savez("reports/fusion/reward_cliff_ranks.npz", **{k: v["ranks"] for k, v in out.items()})
    L += ["", "## If the reward used NDCG@10 (the reported metric) instead", "",
          "| dataset | rows with target in top-10 | rows where NDCG@10 == 0 for any query |", "|---|---|---|"]
    for n, r in out.items():
        L.append(f"| {n} | {100*r['top10']:.1f}% | **{100*(1-r['top10']):.1f}%** |")
    L += ["", "## Which term actually produces the reward spread", "",
          "Standard deviation of each term across rows, under the trained policy's own rank",
          "distribution. A term with near-zero spread contributes no gradient no matter its weight.", "",
          "| dataset | sd of 0.6*NDCG@k | sd of 0.4*global-rank | NDCG term is live on |", "|---|---|---|---|"]
    for n, r in out.items():
        L.append(f"| {n} | {r['sd_ndcg']:.4f} | {r['sd_auc']:.4f} | {100*r['live']:.1f}% of rows |")
    Path(args.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
