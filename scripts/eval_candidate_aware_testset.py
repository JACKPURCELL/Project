"""Natural-distribution TEST-set evaluation for a candidate-aware checkpoint.

Greedy generation, dense retrieval, per-intent NDCG@10 / Recall@5 / Recall@10,
parse success and query length. Balanced sample per intent for comparable per-intent
means, plus a natural-distribution macro (weighted by true test intent frequencies).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input

INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]


def parse_query(text, max_tokens=220):
    raw = text or ""
    s = raw.find("<answer>")
    if s < 0:
        return ""
    s += len("<answer>")
    e = raw.find("</answer>", s)
    body = raw[s:] if e < 0 else raw[s:e]
    try:
        obj = json.loads(body.strip())
    except Exception:
        return ""
    if not isinstance(obj, dict):
        return ""
    v = obj.get("query")
    if not isinstance(v, str) or not v.strip():
        return ""
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(words[:max_tokens]) if len(words) > max_tokens else v.strip()


def ndcg(ranked, targets, k=10):
    if not targets:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in targets)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(targets), k) + 1))
    return dcg / idcg if idcg else 0.0


def recall(ranked, targets, k):
    return len(set(ranked[:k]) & targets) / len(targets) if targets else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-glob", required=True)
    ap.add_argument("--per-intent", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    true_freq = Counter(df["_intent"])
    rng = np.random.default_rng(42)
    picks = []
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        n = min(args.per_intent, len(sub))
        picks.append(sub.loc[rng.choice(sub.index.to_numpy(), size=n, replace=False)])
    sample = pd.concat(picks, ignore_index=True)
    print(f"sampled {len(sample)}; true test freq {dict(true_freq)}")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
               for _, r in sample.iterrows()]
    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=13312, enforce_eager=True, tensor_parallel_size=1)
    gen = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    queries = [parse_query(g.outputs[0].text) for g in gen]
    del llm

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()
    valid = [(i, q) for i, q in enumerate(queries) if q]
    qemb = {}
    for s in range(0, len(valid), 64):
        ch = valid[s:s + 64]
        es = client.embed([query_input(q) for _, q in ch])
        for (i, _), e in zip(ch, es):
            qemb[i] = e.astype(np.float32)

    nd = defaultdict(list); r5 = defaultdict(list); r10 = defaultdict(list)
    qlen = defaultdict(list); parse_ok = defaultdict(list)
    for i, (_, r) in enumerate(sample.iterrows()):
        it = r["_intent"]
        g = r["reward_model"]["ground_truth"]
        g = json.loads(g) if isinstance(g, str) else g
        cand = [str(x) for x in g["candidate_items"]]
        tset = set(str(x) for x in g["target_items"])
        ids, emb = cache.get(cand)
        t = tset & set(ids)
        if not ids or not t:
            continue
        parse_ok[it].append(1.0 if queries[i] else 0.0)
        if not queries[i] or i not in qemb:
            nd[it].append(0.0); r5[it].append(0.0); r10[it].append(0.0)
            continue
        sc = emb @ qemb[i]
        ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
        nd[it].append(ndcg(ranked, t, 10)); r5[it].append(recall(ranked, t, 5)); r10[it].append(recall(ranked, t, 10))
        qlen[it].append(len(queries[i].split()))

    lines = [f"# Test-set eval — {args.label or Path(args.checkpoint).parts[-3]}", "",
             f"- Checkpoint: `{args.checkpoint}`",
             f"- Natural-distribution test, {args.per_intent}/intent balanced sample, greedy, dense retrieval", "",
             "| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |",
             "|---|---|---|---|---|---|---|"]
    macro_nd = []
    nat_nd_num = 0.0; nat_den = 0
    for it in INTENTS:
        if not nd[it]:
            continue
        m = np.mean(nd[it]); macro_nd.append(m)
        lines.append(f"| {it} | {m:.4f} | {np.mean(r5[it]):.4f} | {np.mean(r10[it]):.4f} | "
                     f"{np.mean(parse_ok[it]):.3f} | {np.mean(qlen[it]) if qlen[it] else 0:.0f} | {len(nd[it])} |")
        nat_nd_num += m * true_freq[it]; nat_den += true_freq[it]
    lines.append(f"| **MACRO (bal)** | {np.mean(macro_nd):.4f} | | | | | |")
    lines.append(f"| **NDCG (nat-freq wtd)** | {nat_nd_num/nat_den:.4f} | | | | | |")
    lines.append("")
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
