"""MIND-aligned evaluation on our test subset.

For each distinct impression in the test set:
  - generate greedy queries for whichever intents that impression has (1-4)
  - score ALL candidates with each query, take per-candidate MAX across queries (max-pool)
  - target set = ALL original clicks of that impression (from raw behaviors), NOT split by
    intent and NOT dropping unlabeled clicks
  - pool = all candidates (identical to the raw MIND impression, already verified)
  - metrics: NDCG@10, nDCG@5, MRR (same as the MIND leaderboard)

Caveat baked into the report: the impression set is still the subset where >=1 click
matched an intent rule, and the model is intent-conditioned. So this shows "how much the
intent-split cost us" on evaluated impressions, not a leaderboard-postable number.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
from sft_common import parse_impressions, ppath, load_config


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


def ndcg(ranked, targets, k):
    if not targets:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in targets)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(targets), k) + 1))
    return dcg / idcg if idcg else 0.0


def mrr(ranked, targets):
    for r, n in enumerate(ranked, 1):
        if n in targets:
            return 1.0 / r
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-glob", required=True)
    ap.add_argument("--max-impr", type=int, default=3000)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    # group rows by impression -> list of (intent, prompt)
    byimp = defaultdict(list)
    for _, r in df.iterrows():
        imp = r["extra_info"]["impression_id"]
        byimp[imp].append((r["extra_info"]["intent"], [dict(m) for m in r["prompt"]]))
    imps = list(byimp.keys())
    rng = np.random.default_rng(42)
    if len(imps) > args.max_impr:
        imps = list(rng.choice(imps, size=args.max_impr, replace=False))
    print(f"evaluating {len(imps)} impressions")

    # raw clicks + candidate pool from behaviors (source of truth)
    cfg = load_config()
    beh = pd.read_parquet(ppath(cfg["paths"]["behaviors_parquet"])).set_index("impression_id")

    # build the full generation list: one prompt per (impression, intent)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    gen_items = []  # (imp, intent, rendered_prompt)
    for imp in imps:
        for intent, msgs in byimp[imp]:
            gen_items.append((imp, intent, tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)))
    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=9600, enforce_eager=True, tensor_parallel_size=1)
    out = llm.generate([g[2] for g in gen_items], SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    del llm
    queries_by_imp = defaultdict(list)
    for (imp, intent, _), o in zip(gen_items, out):
        q = parse_query(o.outputs[0].text)
        if q:
            queries_by_imp[imp].append(q)

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()
    # embed all unique queries
    all_q = []
    for imp in imps:
        all_q.extend(queries_by_imp[imp])
    qemb = {}
    uniq = list(dict.fromkeys(all_q))
    for s in range(0, len(uniq), 64):
        ch = uniq[s:s + 64]
        es = client.embed([query_input(q) for q in ch])
        for q, e in zip(ch, es):
            qemb[q] = e.astype(np.float32)

    nd10, nd5, mrrs = [], [], []
    n_clicks_total = 0
    skipped = 0
    for imp in imps:
        raw = beh.loc[imp]
        if isinstance(raw, pd.DataFrame):
            raw = raw.iloc[0]
        impr = [(str(n), int(l)) for n, l in parse_impressions(raw["impressions"])]
        cand = [n for n, _ in impr]
        clicks = set(n for n, l in impr if l == 1)
        ids, emb = cache.get(cand)
        t = clicks & set(ids)
        if not ids or not t:
            skipped += 1
            continue
        qs = queries_by_imp.get(imp, [])
        if not qs:
            skipped += 1
            continue
        # max-pool over the impression's queries
        scores = None
        for q in qs:
            if q not in qemb:
                continue
            s = emb @ qemb[q]
            scores = s if scores is None else np.maximum(scores, s)
        if scores is None:
            skipped += 1
            continue
        ranked = [ids[i] for i in np.argsort(-scores, kind="mergesort")]
        nd10.append(ndcg(ranked, t, 10))
        nd5.append(ndcg(ranked, t, 5))
        mrrs.append(mrr(ranked, t))
        n_clicks_total += len(t)

    lines = [
        "# MIND-aligned evaluation (max-pool over intent queries, all clicks as targets)",
        "",
        f"- Checkpoint: `{args.checkpoint}`",
        f"- Impressions evaluated: {len(nd10)} (skipped {skipped})",
        f"- Mean clicks/impression (targets): {n_clicks_total/max(1,len(nd10)):.2f}",
        "- Pool = full impression candidates (verified identical to raw MIND).",
        "- Target = ALL original clicks (not intent-split, unlabeled clicks kept).",
        "- Query = max-pool over the impression's available intent queries (1-4).",
        "",
        "| metric | value |",
        "|---|---|",
        f"| NDCG@10 | {np.mean(nd10):.4f} |",
        f"| nDCG@5 | {np.mean(nd5):.4f} |",
        f"| MRR | {np.mean(mrrs):.4f} |",
        "",
        "## Caveat",
        "- Impression set is still the subset where >=1 click matched an intent rule (not the full",
        "  MIND impression set), and the model is intent-conditioned. This measures the cost of the",
        "  intent-split under a MIND-style ranking, NOT a leaderboard-postable number.",
        "- MIND leaderboard reference (zetik): AUC 0.7326, MRR 0.3780, nDCG@5 0.4175, nDCG@10 0.4735.",
        "",
    ]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
