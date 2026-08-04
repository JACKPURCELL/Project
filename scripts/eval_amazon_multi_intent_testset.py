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
from thinking_eval import parse_query_thinking, render_prompts, think_stats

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
    ap.add_argument("--thinking", action="store_true",
                    help="induce a reasoning phase before the answer (see src/thinking_eval.py)")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="response budget; 0 = 384 normally, 2048 under --thinking")
    ap.add_argument("--dump-rows", default="",
                    help="write per-row JSONL {intent, truncated, parsed, ndcg10} so a later analysis "
                         "can restrict both arms to the same rows without re-generating")
    ap.add_argument("--max-model-len", type=int, default=0,
                    help="context window override; 0 = protocol default")
    ap.add_argument("--think-parse", action="store_true",
                    help="parse the answer from after a reasoning trace WITHOUT injecting our own "
                         "instruction/prefix — for natively-thinking models whose template already "
                         "opens <think> (e.g. Qwen3-4B-Thinking-2507)")
    args = ap.parse_args()
    max_tokens = args.max_tokens or (2048 if args.thinking else 384)
    # Native thinkers get the plain prompt (their template opens <think> itself);
    # only the *parsing* has to skip the trace.
    think_parse = args.thinking or args.think_parse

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
    prompts = render_prompts(tok, [r for _, r in sample.iterrows()], args.thinking)
    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=(args.max_model_len or 16384) if think_parse else 4608, enforce_eager=True,
              tensor_parallel_size=1)
    gen = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens))
    # Under --thinking the answer follows a reasoning trace that may quote draft queries.
    queries = [parse_query_thinking(g.outputs[0].text) if think_parse
               else parse_query(g.outputs[0].text) for g in gen]
    truncated_row = [g.outputs[0].finish_reason == "length" for g in gen]
    tstats = think_stats(gen)
    print(f"gen stats: {tstats}", flush=True)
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
    rows_out = []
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
            ranks[it].append(len(emb))
            rows_out.append(dict(i=i, intent=it, truncated=truncated_row[i], parsed=False, ndcg10=0.0))
            continue
        scores = emb @ qemb[i]
        pos = float(scores[ti])
        rank = 1 + int(np.count_nonzero(scores > pos))
        ranks[it].append(rank)
        for k in KS:
            nd[it][k].append(1.0 / math.log2(rank + 1) if rank <= k else 0.0)
            rc[it][k].append(1.0 if rank <= k else 0.0)
        rows_out.append(dict(i=i, intent=it, truncated=truncated_row[i], parsed=True,
                             ndcg10=nd[it][10][-1]))

    lines = [f"# Amazon multi-intent test-set eval — {args.label or args.checkpoint}", "",
             f"- {args.per_intent}/intent, full ~{len(emb)} catalog retrieval, greedy",
             f"- Thinking: **{'induced' if args.thinking else ('native' if args.think_parse else 'off')}**, max_tokens={max_tokens}"
             + (f"; traces mean {tstats['out_tok_mean']:.0f} tok (max {tstats['out_tok_max']}), "
                f"truncated {tstats['truncated']}/{tstats['n']}, "
                f"kept `<answer>` {tstats['has_answer']}/{tstats['n']}" if think_parse and tstats else ""),
             "",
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
    if args.dump_rows:
        Path(args.dump_rows).write_text("\n".join(json.dumps(r) for r in rows_out) + "\n")
        print(f"wrote {args.dump_rows} ({len(rows_out)} rows)")
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
