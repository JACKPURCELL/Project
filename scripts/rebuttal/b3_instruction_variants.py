"""B3 — one generated query, m retriever instructions.

Qwen3-Embedding is instruction-aware: the query side is rendered as
`Instruct: <task>\\nQuery: <text>`. So the m retrieval paths can be produced by varying the
*instruction* instead of the *generation* — one 4B forward instead of m, and m embedding calls
(which are ~4 ms each on the 44k catalogue).

Zero-shot only, as the spec asks: it reuses the trained single-query arm's already-dumped queries
and never runs the policy again. Output lands in the same artefact format as `dump_artifacts.py`,
so `a1_fusion_eval.py` scores it exactly like any other arm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common as C
import dump_artifacts as D
import fusion as F

# One instruction per intent, phrased in the register the retriever's own task string uses.
INSTRUCTIONS = {
    "amazon": {
        "personalized": "Given a shopper's next-purchase description, retrieve product listings in "
                        "the fine product category this shopper buys repeatedly.",
        "complementary": "Given a shopper's next-purchase description, retrieve product listings "
                         "that complete a routine started by a recent purchase — accessories, "
                         "follow-on steps and cross-category companions.",
        "trending": "Given a shopper's next-purchase description, retrieve product listings of "
                    "product types that are currently selling heavily.",
        "brand_loyalty": "Given a shopper's next-purchase description, retrieve product listings "
                         "from the brands this shopper already trusts.",
    },
    "mind": {
        "personalized": "Given a description of a reader's news interest, retrieve news articles "
                        "continuing a fine-grained sub-topic this reader returns to.",
        "exploratory": "Given a description of a reader's news interest, retrieve news articles in "
                       "a fresh direction the reader has just turned toward, outside their staples.",
        "trending": "Given a description of a reader's news interest, retrieve broadly popular news "
                    "articles of the moment.",
        "zeitgeist": "Given a description of a reader's news interest, retrieve news articles about "
                     "rapidly breaking events and surging entities.",
    },
    "esci": {
        "exact": "Given a product-retrieval description, retrieve listings that satisfy every "
                 "specification it states.",
        "substitute": "Given a product-retrieval description, retrieve listings that relax one or "
                      "two of its specifications but remain functional alternatives.",
        "complement": "Given a product-retrieval description, retrieve accessories, refills, parts "
                      "and paired items bought and used together with what it describes.",
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--from-arm", default="single_trained")
    ap.add_argument("--arm", default="b3_instr")
    args = ap.parse_args()
    task, intents = args.task, C.TASKS[args.task]["intents"]
    src = F.Arm(task, args.from_arm)

    # (row, lane) jobs reusing the source arm's single query per row
    jobs, texts = [], []
    for key in src.rows:
        n = src.by_row[key].get("single")
        q = src.recs[n]["query_text"] if n is not None else ""
        for lane in intents:
            jobs.append((key, lane, q, n))

    # embed once per (lane, text): the instruction is what varies
    client = C.embedding_client(task)
    uniq = sorted({(lane, q) for _, lane, q, _ in jobs if q})
    wrapped = [f"Instruct: {INSTRUCTIONS[task][lane]}\nQuery: {q.strip()}" for lane, q in uniq]
    # These instructions are longer than the retriever's own task string, so a query that fitted
    # under the 512-token window unwrapped can overflow once wrapped.
    fitted = C.fit_to_embedder([q for _, q in uniq], wrapped)
    wrapped = [f"Instruct: {INSTRUCTIONS[task][lane]}\nQuery: {q.strip()}"
               for (lane, _), q in zip(uniq, fitted)]
    vecs = []
    for s in range(0, len(wrapped), 64):
        vecs.append(np.asarray(client.embed(wrapped[s:s + 64]), dtype=np.float32))
    vecs = np.concatenate(vecs) if vecs else np.zeros((0, 2560), dtype=np.float32)
    vec_of = dict(zip(uniq, vecs))
    print(f"{task}: {len(jobs)} (row,lane) pairs, {len(uniq)} unique (instruction, query) embeddings")

    dim = vecs.shape[1] if len(vecs) else 2560
    qemb = np.zeros((len(jobs), dim), dtype=np.float32)
    for i, (_key, lane, q, _n) in enumerate(jobs):
        if q:
            qemb[i] = vec_of[(lane, q)]

    out = str(F.RAW / f"{task}__{args.arm}")
    recs = []
    if not src.pool_task:
        need, tgts = [], []
        for key, lane, q, n in jobs:
            t = list(src.recs[src.by_row[key][ "single"]]["target_ids"])
            tgts.append(t)
            need.append([src.cat_index[x] for x in t if x in src.cat_index])
        ids, topk_idx, topk_score, ranks = D.retrieve_catalog(task, qemb, need)
        for i, (key, lane, q, n) in enumerate(jobs):
            recs.append(dict(task=task, arm=args.arm, row_id=key[0], gold_intent=key[1],
                             intent=lane, query_text=q, query_len_words=len(q.split()),
                             parsed=bool(q), truncated=False, target_ids=tgts[i],
                             target_global_ranks=(ranks[i] if q else [len(ids)] * len(need[i])),
                             n_target_in_catalog=len(need[i]), catalog_size=int(len(ids))))
        np.savez_compressed(out + ".npz", qemb=qemb.astype(np.float16),
                            topk_idx=topk_idx, topk_score=topk_score)
    else:
        from mind_qwen_embedding import NewsEmbeddingCache
        cache = NewsEmbeddingCache()
        for i, (key, lane, q, n) in enumerate(jobs):
            r0 = src.recs[src.by_row[key]["single"]]
            cand = list(r0.get("pool_ranked") or [])
            cids, cemb = cache.get(cand)
            tset = list(r0["target_ids"])
            if q and len(cids):
                sc = (cemb @ qemb[i]).astype(np.float32)
                order = np.argsort(-sc, kind="mergesort")
                ranked = [cids[j] for j in order]
                rank_of = {nid: r for r, nid in enumerate(ranked, 1)}
                scores = [round(float(sc[j]), 5) for j in order]
            else:
                ranked, rank_of, scores = cids, {}, []
            recs.append(dict(task=task, arm=args.arm, row_id=key[0], gold_intent=key[1],
                             intent=lane, query_text=q, query_len_words=len(q.split()),
                             parsed=bool(q), truncated=False, target_ids=tset,
                             target_global_ranks=[rank_of.get(t, len(cids) + 1) for t in tset if t in cids],
                             n_target_in_catalog=sum(1 for t in tset if t in cids),
                             catalog_size=len(cids), pool_ranked=ranked, pool_scores=scores))
        np.savez_compressed(out + ".npz", qemb=qemb.astype(np.float16))

    Path(out + ".jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    print(f"wrote {out}.jsonl ({len(recs)} records)")


if __name__ == "__main__":
    main()
