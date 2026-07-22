"""Concat-context baseline: use the raw input context as the retrieval query directly
(no LLM generation). Extracts the history/session/context text from each prompt, embeds it,
and ranks. Establishes the "no query generation" floor.

Handles both:
  --mode mind    : rank within the impression candidate pool, per-intent NDCG@10 / Recall
  --mode amazon  : rank the full ~44k catalog, per-intent NDCG@{10,50,100,500}
"""
from __future__ import annotations

import argparse, json, math, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd


def extract_context(user_text, mode):
    """Pull the informative context blocks out of the user prompt to use as a query."""
    if mode == "mind":
        # history + session + trending + zeitgeist (skip candidates & requirements)
        segs = []
        for a, b in [("[LONG-TERM CLICK HISTORY]", "[CURRENT SESSION]"),
                     ("[CURRENT SESSION]", "[TRENDING CONTEXT]"),
                     ("[TRENDING CONTEXT]", "[ZEITGEIST CONTEXT]"),
                     ("[ZEITGEIST CONTEXT]", "[CURRENT IMPRESSION CANDIDATES]")]:
            i = user_text.find(a); j = user_text.find(b)
            if i >= 0 and j >= 0:
                segs.append(user_text[i + len(a):j].strip())
        return " ".join(segs)
    else:  # amazon
        segs = []
        for a, b in [("[PURCHASE HISTORY]", "[RECENT PURCHASES]"),
                     ("[RECENT PURCHASES]", "[TRENDING CONTEXT]"),
                     ("[TRENDING CONTEXT]", "[RETRIEVAL DESCRIPTION REQUIREMENTS]")]:
            i = user_text.find(a); j = user_text.find(b)
            if i >= 0 and j >= 0:
                segs.append(user_text[i + len(a):j].strip())
        return " ".join(segs)


def ndcg(rank, k):
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mind", "amazon"], required=True)
    ap.add_argument("--test-glob", required=True)
    ap.add_argument("--per-intent", type=int, default=512)
    ap.add_argument("--max-query-tokens", type=int, default=220)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    intents = list(dict.fromkeys(df["_intent"]))
    rng = np.random.default_rng(42)
    picks = []
    for it in intents:
        sub = df[df["_intent"] == it]
        picks.append(sub.loc[rng.choice(sub.index.to_numpy(), size=min(args.per_intent, len(sub)), replace=False)])
    sample = pd.concat(picks, ignore_index=True)
    print(f"sampled {len(sample)}: {Counter(sample['_intent'])}", flush=True)

    if args.mode == "mind":
        from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
        cache = NewsEmbeddingCache()
    else:
        from amazon_qwen_embedding import EmbeddingClient, ProductEmbeddingCache, query_input
        cache = ProductEmbeddingCache()
    ec = EmbeddingClient()

    # build concat queries
    def trunc(t):
        w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", t)
        return " ".join(w[:args.max_query_tokens])
    queries = []
    for _, r in sample.iterrows():
        u = next(m["content"] for m in r["prompt"] if m["role"] == "user")
        queries.append(trunc(extract_context(u, args.mode)))

    qemb = {}
    valid = [(i, q) for i, q in enumerate(queries) if q]
    for s in range(0, len(valid), 64):
        ch = valid[s:s + 64]
        for (i, _), e in zip(ch, ec.embed([query_input(q) for _, q in ch])):
            qemb[i] = np.asarray(e, dtype=np.float32)

    if args.mode == "mind":
        KS = [10]
        nd = defaultdict(list); r5 = defaultdict(list); r10 = defaultdict(list)
        for i, (_, r) in enumerate(sample.iterrows()):
            it = r["_intent"]; g = json.loads(r["reward_model"]["ground_truth"])
            ids, emb = cache.get([str(x) for x in g["candidate_items"]])
            t = set(str(x) for x in g["target_items"]) & set(ids)
            if not ids or not t or i not in qemb:
                nd[it].append(0.0); r5[it].append(0.0); r10[it].append(0.0); continue
            sc = emb @ qemb[i]; ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
            dcg = sum(1/math.log2(rr+1) for rr, n in enumerate(ranked[:10], 1) if n in t)
            idcg = sum(1/math.log2(rr+1) for rr in range(1, min(len(t), 10)+1))
            nd[it].append(dcg/idcg if idcg else 0.0)
            r5[it].append(len(set(ranked[:5]) & t)/len(t)); r10[it].append(len(set(ranked[:10]) & t)/len(t))
        lines = [f"# Concat-context baseline (MIND) — no LLM generation", "",
                 "| intent | NDCG@10 | Recall@5 | Recall@10 | n |", "|---|---|---|---|---|"]
        macro = []
        for it in intents:
            macro.append(np.mean(nd[it]))
            lines.append(f"| {it} | {np.mean(nd[it]):.4f} | {np.mean(r5[it]):.4f} | {np.mean(r10[it]):.4f} | {len(nd[it])} |")
        lines.append(f"| **MACRO** | {np.mean(macro):.4f} | | | |")
    else:
        emb = np.asarray(cache.embeddings, dtype=np.float32)
        KS = [10, 50, 100, 500]
        nd = {it: defaultdict(list) for it in intents}; ranks = defaultdict(list)
        for i, (_, r) in enumerate(sample.iterrows()):
            it = r["_intent"]; g = json.loads(r["reward_model"]["ground_truth"])
            ti = cache.target_index(str(g["target_item"]))
            if ti is None:
                continue
            if i not in qemb:
                for k in KS:
                    nd[it][k].append(0.0)
                ranks[it].append(len(emb)); continue
            sc = emb @ qemb[i]; rank = 1 + int(np.count_nonzero(sc > sc[ti]))
            ranks[it].append(rank)
            for k in KS:
                nd[it][k].append(ndcg(rank, k))
        lines = [f"# Concat-context baseline (Amazon) — no LLM generation", "",
                 "| intent | N@10 | N@50 | N@100 | N@500 | rank | n |", "|---|---|---|---|---|---|---|"]
        macro = {k: [] for k in KS}
        for it in intents:
            if not ranks[it]:
                continue
            for k in KS:
                macro[k].append(np.mean(nd[it][k]))
            lines.append(f"| {it} | {np.mean(nd[it][10]):.4f} | {np.mean(nd[it][50]):.4f} | {np.mean(nd[it][100]):.4f} | {np.mean(nd[it][500]):.4f} | {np.median(ranks[it]):.0f} | {len(ranks[it])} |")
        lines.append(f"| **MACRO** | {np.mean(macro[10]):.4f} | {np.mean(macro[50]):.4f} | {np.mean(macro[100]):.4f} | {np.mean(macro[500]):.4f} | | |")

    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
