"""Amazon multi-intent test-set eval — full-catalog (~44k) retrieval.

Per-intent balanced sample. Generate query with the trained model (greedy), rank the whole
embedded catalog, report NDCG@{10,50,100,500} and Recall@{10,50,100,500} + mean target rank.
Single target per row (leave-one-out), so NDCG@k = 1/log2(rank+1) if rank<=k else 0.
"""
from __future__ import annotations

import argparse, json, math, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd

from amazon_qwen_embedding import EmbeddingClient, ProductEmbeddingCache, query_input

INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]


def parse_query(text, mx=220):
    raw = text or ""; s = raw.find("<answer>")
    if s < 0:
        m = re.search(r'\{"query"\s*:\s*"(.*?)"', raw, re.S); v = m.group(1) if m else ""
    else:
        s += len("<answer>"); e = raw.find("</answer>", s); b = raw[s:] if e < 0 else raw[s:e]
        try:
            v = json.loads(b.strip()).get("query", "")
        except Exception:
            m = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S); v = m.group(1) if m else ""
    if not isinstance(v, str):
        return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(w[:mx]) if len(w) > mx else v.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-glob", default="data/processed/amazon_multi_intent/test-*.parquet")
    ap.add_argument("--per-intent", type=int, default=512)
    ap.add_argument("--gpu-mem", type=float, default=0.40)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    rng = np.random.default_rng(42)
    picks = []
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        n = min(args.per_intent, len(sub))
        picks.append(sub.loc[rng.choice(sub.index.to_numpy(), size=n, replace=False)])
    sample = pd.concat(picks, ignore_index=True)
    print(f"sampled {len(sample)}: {Counter(sample['_intent'])}", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
               for _, r in sample.iterrows()]
    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=4608, enforce_eager=True, tensor_parallel_size=1)
    gen = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    queries = [parse_query(g.outputs[0].text) for g in gen]
    del llm

    cache = ProductEmbeddingCache()
    ec = EmbeddingClient()
    valid = [(i, q) for i, q in enumerate(queries) if q]
    qemb = {}
    for s in range(0, len(valid), 64):
        ch = valid[s:s + 64]
        for (i, _), e in zip(ch, ec.embed([query_input(q) for _, q in ch])):
            qemb[i] = np.asarray(e, dtype=np.float32)

    KS = [10, 50, 100, 500]
    nd = {it: defaultdict(list) for it in INTENTS}
    rc = {it: defaultdict(list) for it in INTENTS}
    ranks = defaultdict(list)
    parse_ok = defaultdict(list)
    emb = np.asarray(cache.embeddings, dtype=np.float32)
    for i, (_, r) in enumerate(sample.iterrows()):
        it = r["_intent"]
        g = json.loads(r["reward_model"]["ground_truth"])
        ti = cache.target_index(str(g["target_item"]))
        parse_ok[it].append(1.0 if queries[i] else 0.0)
        if ti is None:
            continue
        if i not in qemb:
            for k in KS:
                nd[it][k].append(0.0); rc[it][k].append(0.0)
            ranks[it].append(len(emb)); continue
        scores = emb @ qemb[i]
        pos = float(scores[ti])
        rank = 1 + int(np.count_nonzero(scores > pos))
        ranks[it].append(rank)
        for k in KS:
            nd[it][k].append(1.0 / math.log2(rank + 1) if rank <= k else 0.0)
            rc[it][k].append(1.0 if rank <= k else 0.0)

    lines = [f"# Amazon multi-intent test-set eval — {args.label or args.checkpoint}", "",
             f"- {args.per_intent}/intent, full ~{len(emb)} catalog retrieval, greedy", "",
             "| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | rank | parse | n |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    macro = {k: [] for k in KS}
    for it in INTENTS:
        if not ranks[it]:
            continue
        n = len(ranks[it])
        for k in KS:
            macro[k].append(np.mean(nd[it][k]))
        lines.append(f"| {it} | {np.mean(nd[it][10]):.4f} | {np.mean(nd[it][50]):.4f} | {np.mean(nd[it][100]):.4f} | "
                     f"{np.mean(nd[it][500]):.4f} | {np.mean(rc[it][10]):.3f} | {np.mean(rc[it][100]):.3f} | "
                     f"{np.mean(rc[it][500]):.3f} | {np.median(ranks[it]):.0f} | {np.mean(parse_ok[it]):.2f} | {n} |")
    lines.append(f"| **MACRO** | {np.mean(macro[10]):.4f} | {np.mean(macro[50]):.4f} | {np.mean(macro[100]):.4f} | {np.mean(macro[500]):.4f} | | | | | | |")
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
