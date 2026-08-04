"""Base-model single-query eval (candidate-pool口径). One generic query per impression,
union target, rank within the impression candidate pool. Reports NDCG@10/MRR/Recall.
Works for MIND (mind_single_query test). Default checkpoint = base Qwen.
"""
import argparse, json, math, re
from pathlib import Path
import numpy as np, pandas as pd
from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input


def pq(t, mx=220, salvage=False):
    """Extract the query from a generation.

    salvage=False mirrors the training reward exactly: a run-on generation that hit max_tokens
    leaves the JSON/<answer> unclosed, so it yields "" and is scored 0. salvage=True recovers the
    query text from such a generation, which separates 'the policy retrieves badly' from 'the
    policy did not stop talking'.
    """
    s = (t or "").find("<answer>")
    if s < 0: return ""
    b = (t or "")[s + 8:]
    e = b.find("</answer>")
    partial = e < 0
    b = b if partial else b[:e]
    try:
        v = json.loads(b.strip()).get("query", "")
    except Exception:
        if not salvage: return ""
        m = re.search(r'"query"\s*:\s*"(.*?)"\s*[},]', b, re.S) or re.search(r'"query"\s*:\s*"(.*)', b, re.S)
        v = m.group(1) if m else ""
    if not isinstance(v, str): return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v); return " ".join(w[:mx])


def ndcg(ranked, t, k):
    if not t: return 0.0
    dcg = sum(1/math.log2(r+1) for r, n in enumerate(ranked[:k], 1) if n in t)
    idcg = sum(1/math.log2(r+1) for r in range(1, min(len(t), k)+1)); return dcg/idcg if idcg else 0.0


def mrr(ranked, t):
    for r, n in enumerate(ranked, 1):
        if n in t: return 1/r
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--test-glob", default="data/processed/mind_single_query_next1/test-*.parquet")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--gpu-mem", type=float, default=0.4)
    ap.add_argument("--label", default="base-single")
    ap.add_argument("--max-tokens", type=int, default=384,
                    help="response budget; 384 matches the training-time max_response_length")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    rng = np.random.default_rng(42)
    if len(df) > args.n:
        df = df.iloc[rng.choice(len(df), size=args.n, replace=False)].reset_index(drop=True)
    print(f"rows: {len(df)}", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, r in df.iterrows()]
    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem, max_model_len=13312, enforce_eager=True, tensor_parallel_size=1)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens))
    del llm
    raw = [o.outputs[0].text for o in outs]
    truncated = sum(1 for o in outs if o.outputs[0].finish_reason == "length")
    strict = [pq(t) for t in raw]
    salvaged = [pq(t, salvage=True) for t in raw]
    print(f"truncated (hit {args.max_tokens} tokens): {truncated}/{len(outs)}  "
          f"unparseable strict: {sum(1 for q in strict if not q)}  "
          f"salvaged: {sum(1 for q in salvaged if not q)}", flush=True)

    cache = NewsEmbeddingCache(); ec = EmbeddingClient()

    def score(gen):
        qe = {}
        valid = [(i, q) for i, q in enumerate(gen) if q]
        for s in range(0, len(valid), 64):
            ch = valid[s:s+64]
            for (i, _), e in zip(ch, ec.embed([query_input(q) for _, q in ch])): qe[i] = np.asarray(e, np.float32)
        nd, mr, r10, aucs = [], [], [], []
        for i, (_, r) in enumerate(df.iterrows()):
            g = json.loads(r["reward_model"]["ground_truth"])
            ids, emb = cache.get([str(x) for x in g["candidate_items"]])
            t = set(str(x) for x in g["target_items"]) & set(ids)
            if not ids or not t: continue
            if i not in qe:
                nd.append(0.0); mr.append(0.0); r10.append(0.0); continue
            sc = emb @ qe[i]; order = np.argsort(-sc, kind="mergesort"); ranked = [ids[j] for j in order]
            nd.append(ndcg(ranked, t, 10)); mr.append(mrr(ranked, t))
            r10.append(len(set(ranked[:10]) & t)/len(t))
            labels = np.array([1 if n in t else 0 for n in ids])
            if labels.sum() and labels.sum() < len(labels):
                ru = np.empty(len(sc)); ru[order[::-1]] = np.arange(1, len(sc)+1)
                npos = int(labels.sum())
                aucs.append((ru[labels == 1].sum() - npos*(npos+1)/2) / (npos*(len(labels)-npos)))
        words = [len(q.split()) for q in gen if q]
        return dict(n=len(nd), ndcg=np.mean(nd), mrr=np.mean(mr), r10=np.mean(r10),
                    auc=np.mean(aucs) if aucs else float("nan"),
                    parse=sum(1 for q in gen if q)/max(1, len(gen)),
                    words=np.mean(words) if words else 0.0)

    S, V = score(strict), score(salvaged)
    lines = [f"# {args.label} — single-query, candidate-pool口径", "",
             f"- {S['n']} impressions, union target",
             f"- greedy decoding, max_tokens={args.max_tokens} (= training max_response_length); "
             f"{truncated}/{len(outs)} generations hit the cap",
             "- `strict` = training reward's parser (unclosed `<answer>` scores 0); "
             "`salvaged` = query text recovered from truncated generations", "",
             "| metric | strict | salvaged |", "|---|---|---|",
             f"| NDCG@10 | {S['ndcg']:.4f} | {V['ndcg']:.4f} |",
             f"| MRR | {S['mrr']:.4f} | {V['mrr']:.4f} |",
             f"| Recall@10 | {S['r10']:.4f} | {V['r10']:.4f} |",
             f"| AUC | {S['auc']:.4f} | {V['auc']:.4f} |",
             f"| parse rate | {S['parse']:.3f} | {V['parse']:.3f} |",
             f"| mean query words | {S['words']:.1f} | {V['words']:.1f} |"]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
