"""Why does the trained MIND single-query policy score 0.113 on the test set when validation
reported 0.410? Dump its generations and per-row NDCG on a small sample."""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def pq(t, mx=220):
    import re
    s = (t or "").find("<answer>")
    if s < 0:
        m = re.search(r'\{"query"\s*:\s*"(.*?)"', t or "", re.S)
        v = m.group(1) if m else ""
    else:
        s += 8
        e = t.find("</answer>", s)
        b = t[s:] if e < 0 else t[s:e]
        try:
            v = json.loads(b.strip()).get("query", "")
        except Exception:
            m = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S)
            v = m.group(1) if m else ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v or "")
    return " ".join(w[:mx])


def ndcg(ranked, t, k=10):
    if not t:
        return 0.0
    dcg = sum(1 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in t)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(t), k) + 1))
    return dcg / idcg if idcg else 0.0


def main():
    from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    ck = sys.argv[1] if len(sys.argv) > 1 else \
        "checkpoints/mind_single_query_multi_400step/global_step_400/actor/merged_hf"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    df = pd.concat([pd.read_parquet(p) for p in
                    sorted(glob.glob("data/processed/mind_single_query_multi_next1/test-*.parquet"))],
                   ignore_index=True)
    rng = np.random.default_rng(42)
    df = df.iloc[rng.choice(len(df), size=2000, replace=False)].reset_index(drop=True).head(n)

    tok = AutoTokenizer.from_pretrained(ck)
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for _, r in df.iterrows()]
    llm = LLM(model=ck, dtype="bfloat16", gpu_memory_utilization=0.24, max_model_len=13312,
              enforce_eager=True, tensor_parallel_size=1)
    raw = [o.outputs[0].text for o in llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=384))]
    del llm
    queries = [pq(t) for t in raw]
    print(f"empty queries: {sum(1 for q in queries if not q)}/{len(queries)}")
    for t in raw[:3]:
        print("=" * 80)
        print(t[:700])

    cache = NewsEmbeddingCache()
    ec = EmbeddingClient()
    vecs = {}
    valid = [(i, q) for i, q in enumerate(queries) if q]
    for s in range(0, len(valid), 64):
        ch = valid[s:s + 64]
        for (i, _), e in zip(ch, ec.embed([query_input(q) for _, q in ch])):
            vecs[i] = np.asarray(e, np.float32)

    scores, skipped = [], 0
    for i, (_, r) in enumerate(df.iterrows()):
        g = json.loads(r["reward_model"]["ground_truth"])
        ids, emb = cache.get([str(x) for x in g["candidate_items"]])
        tgt = set(str(x) for x in g["target_items"]) & set(ids)
        if not ids or not tgt:
            skipped += 1
            continue
        if i not in vecs:
            scores.append(0.0)
            continue
        sc = emb @ vecs[i]
        order = np.argsort(-sc, kind="mergesort")
        scores.append(ndcg([ids[j] for j in order], tgt, 10))
    print(f"rows scored {len(scores)}, skipped {skipped}, NDCG@10 {np.mean(scores):.4f}")
    print("query word counts:", [len(q.split()) for q in queries[:10]])


if __name__ == "__main__":
    main()
