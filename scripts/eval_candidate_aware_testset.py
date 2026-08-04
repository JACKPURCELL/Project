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
from thinking_eval import parse_query_thinking, render_prompts, think_stats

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
    prompts = render_prompts(tok, [r for _, r in sample.iterrows()], args.thinking)
    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=(args.max_model_len or 24576) if think_parse else 13312, enforce_eager=True,
              tensor_parallel_size=1)
    gen = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens))
    # Under --thinking the answer sits after a reasoning trace that may quote draft queries, so it
    # must be parsed from the post-trace segment; otherwise keep the original parser byte-for-byte.
    queries = [parse_query_thinking(g.outputs[0].text) if think_parse
               else parse_query(g.outputs[0].text) for g in gen]
    truncated_row = [g.outputs[0].finish_reason == "length" for g in gen]
    tstats = think_stats(gen)
    print(f"gen stats: {tstats}", flush=True)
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
    rows_out = []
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
            rows_out.append(dict(i=i, intent=it, truncated=truncated_row[i], parsed=False, ndcg10=0.0))
            continue
        sc = emb @ qemb[i]
        ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
        nd[it].append(ndcg(ranked, t, 10)); r5[it].append(recall(ranked, t, 5)); r10[it].append(recall(ranked, t, 10))
        qlen[it].append(len(queries[i].split()))
        rows_out.append(dict(i=i, intent=it, truncated=truncated_row[i], parsed=True,
                             ndcg10=nd[it][-1]))

    lines = [f"# Test-set eval — {args.label or Path(args.checkpoint).parts[-3]}", "",
             f"- Checkpoint: `{args.checkpoint}`",
             f"- Natural-distribution test, {args.per_intent}/intent balanced sample, greedy, dense retrieval",
             f"- Thinking: **{'induced' if args.thinking else ('native' if args.think_parse else 'off')}**, max_tokens={max_tokens}"
             + (f"; traces mean {tstats['out_tok_mean']:.0f} tok (max {tstats['out_tok_max']}), "
                f"truncated {tstats['truncated']}/{tstats['n']}, "
                f"kept `<answer>` {tstats['has_answer']}/{tstats['n']}" if think_parse else ""), "",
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
    if args.dump_rows:
        Path(args.dump_rows).write_text("\n".join(json.dumps(r) for r in rows_out) + "\n")
        print(f"wrote {args.dump_rows} ({len(rows_out)} rows)")
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
