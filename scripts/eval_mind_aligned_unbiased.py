"""UNBIASED MIND-aligned evaluation.

Fixes the label leak in eval_mind_aligned_impression.py: previously we only used the
intent queries that EXISTED in the dataset for an impression, but those exist only
because the click matched that intent's rule — so query choice leaked the click label.

Here: for EVERY impression, force-generate ALL FOUR intent queries from the SAME shared
context (history/session/trending/zeitgeist/candidates), independent of any label. Then
max-pool the 4 query-candidate similarities and rank the full pool against ALL clicks.
This is the deployable setting: given a new impression, you don't know the intent, so you
run all four and pool.

We reconstruct the 4 prompts per impression by pulling the shared context text out of one
existing row (context blocks are intent-independent) and re-rendering with build_messages.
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
from mind_candidate_aware_intent_prompt import build_messages, INTENT_LABELS
from sft_common import parse_impressions, ppath, load_config

INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]

# section markers in the user prompt (intent-independent blocks)
SECTIONS = [
    ("hist", "[LONG-TERM CLICK HISTORY]", "[CURRENT SESSION]"),
    ("sess", "[CURRENT SESSION]", "[TRENDING CONTEXT]"),
    ("trend", "[TRENDING CONTEXT]", "[ZEITGEIST CONTEXT]"),
    ("zeit", "[ZEITGEIST CONTEXT]", "[CURRENT IMPRESSION CANDIDATES]"),
    ("cand", "[CURRENT IMPRESSION CANDIDATES]", "[RETRIEVAL DESCRIPTION REQUIREMENTS]"),
]


def extract_block(user, start_mark, end_mark):
    i = user.find(start_mark)
    j = user.find(end_mark)
    if i < 0 or j < 0:
        return ""
    body = user[i + len(start_mark):j].strip()
    # strip the fixed one-line descriptions the template prepends
    return body


def raw_context(user):
    """Pull the raw content each block carries, stripping the fixed helper lines the
    template adds so build_messages can re-wrap them identically."""
    out = {}
    for key, a, b in SECTIONS:
        out[key] = extract_block(user, a, b)
    return out


# The template prepends a helper sentence inside each block; build_messages re-adds it.
# To avoid double text we instead reconstruct the *inputs* build_messages expects, which
# are the post-helper contents. Simplest robust path: take the existing rendered user
# content and only swap the intent-specific parts. But intent parts are system + [INTENT]
# + [INTENT OBJECTIVE]. We rebuild the whole thing via build_messages using the raw block
# bodies minus their helper lines.

HELPER_PREFIX = {
    "hist": "Older clicked news, excluding the current session.\n",
    "sess": "The most recent clicks before this impression. The current clicked news is never shown as clicked.\n",
    "trend": "Popular topics available before this impression.\n",
    "zeit": "Burst events and entities available before this impression.\n",
    "cand": ("These are all news articles available for ranking in this impression. Their display numbers are reading aids only,\nnot stable ids. No click labels are shown.\n"),
}


def strip_helper(key, body):
    h = HELPER_PREFIX[key].strip()
    if body.startswith(h):
        return body[len(h):].strip()
    return body


def parse_query(text, max_tokens=220):
    raw = text or ""
    s = raw.find("<answer>")
    if s < 0:
        return ""
    s += len("<answer>")
    e = raw.find("</answer>", s)
    b = raw[s:] if e < 0 else raw[s:e]
    try:
        obj = json.loads(b.strip())
    except Exception:
        return ""
    if not isinstance(obj, dict):
        return ""
    v = obj.get("query")
    if not isinstance(v, str) or not v.strip():
        return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(w[:max_tokens]) if len(w) > max_tokens else v.strip()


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
    ap.add_argument("--max-impr", type=int, default=2000)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    # one representative row per impression (context is intent-independent)
    seen = {}
    for _, r in df.iterrows():
        imp = r["extra_info"]["impression_id"]
        if imp not in seen:
            seen[imp] = r
    imps = list(seen.keys())
    rng = np.random.default_rng(42)
    if len(imps) > args.max_impr:
        imps = list(rng.choice(imps, size=args.max_impr, replace=False))
    print(f"impressions: {len(imps)}")

    # rebuild 4 prompts per impression from shared context
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)

    gen_items = []  # (imp, intent, rendered)
    for imp in imps:
        u = next(m["content"] for m in seen[imp]["prompt"] if m["role"] == "user")
        ctx = raw_context(u)
        fields = {
            "long_term_history": strip_helper("hist", ctx["hist"]),
            "current_session": strip_helper("sess", ctx["sess"]),
            "trending_context": strip_helper("trend", ctx["trend"]),
            "zeitgeist_context": strip_helper("zeit", ctx["zeit"]),
            "candidate_news": strip_helper("cand", ctx["cand"]),
        }
        for intent in INTENTS:
            msgs = build_messages(intent=intent, template_version="v2", **fields)
            gen_items.append((imp, intent,
                              tok.apply_chat_template(msgs, tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)))

    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=13312, enforce_eager=True, tensor_parallel_size=1)
    out = llm.generate([g[2] for g in gen_items], SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    del llm
    q_by_imp = defaultdict(list)
    for (imp, intent, _), o in zip(gen_items, out):
        q = parse_query(o.outputs[0].text)
        if q:
            q_by_imp[imp].append(q)

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()
    uniq = list(dict.fromkeys(q for imp in imps for q in q_by_imp[imp]))
    qemb = {}
    for s in range(0, len(uniq), 64):
        ch = uniq[s:s + 64]
        for q, e in zip(ch, client.embed([query_input(q) for q in ch])):
            qemb[q] = e.astype(np.float32)

    beh = pd.read_parquet(ppath(load_config()["paths"]["behaviors_parquet"])).set_index("impression_id")
    nd10, nd5, mrrs = [], [], []
    tot_clicks = 0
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
        qs = q_by_imp.get(imp, [])
        if not ids or not t or not qs:
            skipped += 1
            continue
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
        nd10.append(ndcg(ranked, t, 10)); nd5.append(ndcg(ranked, t, 5)); mrrs.append(mrr(ranked, t))
        tot_clicks += len(t)

    lines = [
        "# UNBIASED MIND-aligned eval (all 4 intent queries per impression, no label leak)",
        "",
        f"- Checkpoint: `{args.checkpoint}`",
        f"- Impressions: {len(nd10)} (skipped {skipped})",
        f"- Mean clicks/impression: {tot_clicks/max(1,len(nd10)):.2f}",
        "- For EVERY impression, all 4 intent queries generated from shared context (no label used to pick queries).",
        "- Query choice is label-independent; max-pool over 4; targets = ALL clicks; pool = full candidates.",
        "",
        "| metric | value |",
        "|---|---|",
        f"| NDCG@10 | {np.mean(nd10):.4f} |",
        f"| nDCG@5 | {np.mean(nd5):.4f} |",
        f"| MRR | {np.mean(mrrs):.4f} |",
        "",
        "## vs biased version & leaderboard",
        "- Biased (label-picked queries) v3: NDCG@10 0.4324, MRR 0.4000",
        "- MIND leaderboard zetik: MRR 0.3780, nDCG@5 0.4175, nDCG@10 0.4735",
        "- Caveat: impression set is still our test subset; split is our seed-42 split, not official dev.",
        "",
    ]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
