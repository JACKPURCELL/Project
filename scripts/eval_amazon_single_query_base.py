"""Amazon base single-query eval (full-catalog口径). Reuses amazon multi test rows, dedups
to unique (user,target), swaps to the generic single-query prompt, ranks full ~44k catalog.
Reports NDCG@10/50/100/500 + Recall.
"""
import argparse, json, math, re
from pathlib import Path
import numpy as np, pandas as pd
from amazon_qwen_embedding import EmbeddingClient, ProductEmbeddingCache, query_input
from amazon_multi_intent_prompt import build_single_messages

CTX = [("hist", "[PURCHASE HISTORY]", "[RECENT PURCHASES]", "Oldest to newest. The target purchase is not included. Each line: category | brand | title."),
       ("recent", "[RECENT PURCHASES]", "[TRENDING CONTEXT]", "The shopper's most recent purchases (the immediate lead-in to the next purchase)."),
       ("trend", "[TRENDING CONTEXT]", "[RETRIEVAL DESCRIPTION REQUIREMENTS]", "Product types selling heavily in the recent window before this purchase.")]


def blocks(u):
    out = {}
    for k, a, b, helper in CTX:
        i = u.find(a); j = u.find(b)
        seg = u[i+len(a):j].strip() if i >= 0 and j >= 0 else ""
        out[k] = seg[len(helper):].strip() if seg.startswith(helper.strip()) else seg
    return out


def pq(t, mx=220):
    s = (t or "").find("<answer>")
    if s < 0:
        m = re.search(r'\{"query"\s*:\s*"(.*?)"', t or "", re.S); v = m.group(1) if m else ""
    else:
        s += 8; e = t.find("</answer>", s); b = t[s:] if e < 0 else t[s:e]
        try: v = json.loads(b.strip()).get("query", "")
        except:
            m = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S); v = m.group(1) if m else ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v or ""); return " ".join(w[:mx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--gpu-mem", type=float, default=0.4)
    ap.add_argument("--label", default="Amazon base single-query")
    ap.add_argument("--out", default="reports/amazon_base_singlequery.md")
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob("data/processed/amazon_multi_intent/test-*.parquet"))], ignore_index=True)
    # dedup to unique (user,target)
    df["_key"] = df["extra_info"].map(lambda v: f"{v['user_id']}_{v['target_item']}")
    df = df.drop_duplicates("_key").reset_index(drop=True)
    rng = np.random.default_rng(42)
    if len(df) > args.n:
        df = df.iloc[rng.choice(len(df), size=args.n, replace=False)].reset_index(drop=True)
    print(f"unique (user,target) rows: {len(df)}", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    prompts = []
    for _, r in df.iterrows():
        u = next(m["content"] for m in r["prompt"] if m["role"] == "user")
        b = blocks(u)
        msgs = build_single_messages(purchase_history=b["hist"], recent_purchases=b["recent"], trending_context=b["trend"])
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem, max_model_len=4608, enforce_eager=True, tensor_parallel_size=1)
    gen = [pq(o.outputs[0].text) for o in llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))]
    del llm

    cache = ProductEmbeddingCache(); ec = EmbeddingClient()
    qe = {}
    valid = [(i, q) for i, q in enumerate(gen) if q]
    for s in range(0, len(valid), 64):
        ch = valid[s:s+64]
        for (i, _), e in zip(ch, ec.embed([query_input(q) for _, q in ch])): qe[i] = np.asarray(e, np.float32)
    emb = np.asarray(cache.embeddings, dtype=np.float32)

    KS = [10, 50, 100, 500]
    nd = {k: [] for k in KS}; ranks = []
    for i, (_, r) in enumerate(df.iterrows()):
        g = json.loads(r["reward_model"]["ground_truth"])
        ti = cache.target_index(str(g["target_item"]))
        if ti is None: continue
        if i not in qe:
            for k in KS: nd[k].append(0.0)
            ranks.append(len(emb)); continue
        sc = emb @ qe[i]; rank = 1 + int(np.count_nonzero(sc > sc[ti])); ranks.append(rank)
        for k in KS: nd[k].append(1.0/math.log2(rank+1) if rank <= k else 0.0)

    lines = [f"# {args.label} — full-catalog", "", f"- {len(ranks)} impressions, single query, ~{len(emb)} pool", "",
             "| N@10 | N@50 | N@100 | N@500 | median rank |", "|---|---|---|---|---|",
             f"| {np.mean(nd[10]):.4f} | {np.mean(nd[50]):.4f} | {np.mean(nd[100]):.4f} | {np.mean(nd[500]):.4f} | {np.median(ranks):.0f} |"]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
