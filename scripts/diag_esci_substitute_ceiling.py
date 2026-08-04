"""Why are ESCI exact/substitute tied with the raw search query? (no GPU generation needed)

Two different mechanisms are hypothesized:
  exact      — the raw 3.5-word query is already an approximate description of the target product, so
               there is nothing for a rewrite to add; expansion only adds specifications the
               annotated products may not carry.
  substitute — the metric asks us to rank Substitute products ABOVE Exact ones (exacts are hard
               negatives), but a substitute's title is semantically near-identical to an exact's, and
               "give me an alternative rather than the thing itself" is a set-level constraint that no
               single bi-encoder query string can express.

This tests the substitute claim directly, using only the raw query and the cached catalog embeddings:
for each query, where do the substitute positives rank relative to the exact positives? If exacts
systematically outrank substitutes, the substitute score is capped by the protocol, not by the policy
-- so the tie is a ceiling, and it sits at a LOW value rather than a solved one.
"""
from __future__ import annotations

import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from esci_qwen_embedding import CatalogEmbeddings, EmbeddingClient, query_input


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-glob", default="data/processed/esci_multi_intent/test-*.parquet")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    df["_qid"] = df["extra_info"].map(lambda v: v["query_id"])
    rng = np.random.default_rng(42)
    qids = np.asarray(sorted(df["_qid"].unique()))
    pick = set(rng.choice(qids, size=min(args.n, len(qids)), replace=False).tolist())
    sample = df[df["_qid"].isin(pick)].reset_index(drop=True)

    catalog = CatalogEmbeddings()
    emb = np.asarray(catalog.embeddings, dtype=np.float32)
    client = EmbeddingClient()

    # positives per (qid, intent), and the raw query per qid
    pos: dict[tuple, np.ndarray] = {}
    raw: dict[str, str] = {}
    for _, r in sample.iterrows():
        gt = json.loads(r["reward_model"]["ground_truth"])
        pos[(r["_qid"], r["_intent"])] = catalog.rows_for(gt["positives"])
        raw[r["_qid"]] = gt["query"]

    qids_l = sorted(raw)
    vec: dict[str, np.ndarray] = {}
    for s in range(0, len(qids_l), 64):
        chunk = qids_l[s:s + 64]
        for q, v in zip(chunk, client.embed([query_input(raw[q]) for q in chunk])):
            vec[q] = np.asarray(v, dtype=np.float32)

    st = defaultdict(list)
    for q in qids_l:
        ex, su, co = (pos.get((q, i), np.array([], int)) for i in ("exact", "substitute", "complement"))
        if ex.size == 0 or su.size == 0:
            continue
        sc = emb @ vec[q]
        rank = lambda rows: np.sort(1 + np.count_nonzero(sc[None, :] > sc[rows][:, None], axis=1))
        rex, rsu = rank(ex), rank(su)
        st["med_rank_exact"].append(float(np.median(rex)))
        st["med_rank_sub"].append(float(np.median(rsu)))
        # of the top-10 retrieved items that are judged at all, what fraction are exact vs substitute?
        top10 = set(np.argsort(-sc)[:10].tolist())
        n_ex, n_su = len(top10 & set(ex.tolist())), len(top10 & set(su.tolist()))
        st["top10_exact"].append(n_ex); st["top10_sub"].append(n_su)
        if n_ex + n_su:
            st["share_exact_of_judged_top10"].append(n_ex / (n_ex + n_su))
        # does the best exact outrank the best substitute?
        st["best_exact_beats_best_sub"].append(1.0 if rex[0] < rsu[0] else 0.0)
        # how many exacts sit above the first substitute? (these are the hard negatives blocking us)
        st["exacts_above_first_sub"].append(float(np.count_nonzero(rex < rsu[0])))
        st["n_exact"].append(float(ex.size)); st["n_sub"].append(float(su.size))
        st["n_comp"].append(float(co.size))

    L = [f"# ESCI: is the substitute score capped by the protocol? (raw query, {len(st['n_exact'])} queries)", "",
         "Retrieval with the shopper's raw query, full 205,594-product catalog. Substitute positives are",
         "scored with the same query's Exact positives left in as hard negatives.", "",
         "| quantity | value |", "|---|---|",
         f"| median rank of Exact positives (median over queries) | {np.median(st['med_rank_exact']):.0f} |",
         f"| median rank of Substitute positives | {np.median(st['med_rank_sub']):.0f} |",
         f"| best Exact outranks best Substitute | {np.mean(st['best_exact_beats_best_sub']):.2f} |",
         f"| Exact positives sitting above the first Substitute (mean) | {np.mean(st['exacts_above_first_sub']):.1f} |",
         f"| judged items in top-10 that are Exact (share) | {np.mean(st['share_exact_of_judged_top10']):.2f} |",
         f"| Exact positives in top-10 (mean) | {np.mean(st['top10_exact']):.2f} |",
         f"| Substitute positives in top-10 (mean) | {np.mean(st['top10_sub']):.2f} |",
         f"| positives per query: exact / substitute / complement | "
         f"{np.mean(st['n_exact']):.1f} / {np.mean(st['n_sub']):.1f} / {np.mean(st['n_comp']):.1f} |"]
    text = "\n".join(L)
    Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
