"""A2 ablation eval: single-query vs multi-intent v5, SAME口径.

Impressions + union-of-intent-matched-clicks targets come from the single-query test set
(one row per impression, target = union of intent-matched clicks). Both models ranked on
the full candidate pool against the SAME union target:
  - single: its one generated query
  - multi (v5): its 4 intent queries, max-pooled per candidate
Metrics: NDCG@10, nDCG@5, MRR. This is the fair "1 query vs 4" comparison.
"""
from __future__ import annotations

import argparse, json, math, re
from pathlib import Path
import numpy as np, pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
from mind_candidate_aware_intent_prompt import build_messages

INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]
CTX_MARKS = [
    ("hist", "[LONG-TERM CLICK HISTORY]", "[CURRENT SESSION]",
     "Older clicked news, excluding the current session."),
    ("sess", "[CURRENT SESSION]", "[TRENDING CONTEXT]",
     "The most recent clicks before this impression. The current clicked news is never shown as clicked."),
    ("trend", "[TRENDING CONTEXT]", "[ZEITGEIST CONTEXT]", "Popular topics available before this impression."),
    ("zeit", "[ZEITGEIST CONTEXT]", "[CURRENT IMPRESSION CANDIDATES]", "Burst events and entities available before this impression."),
    ("cand", "[CURRENT IMPRESSION CANDIDATES]", "[RETRIEVAL DESCRIPTION REQUIREMENTS]",
     "These are all news articles available for ranking in this impression. Their display numbers are reading aids only,\nnot stable ids. No click labels are shown."),
]


def ctx_blocks(user):
    out = {}
    for key, a, b, helper in CTX_MARKS:
        i = user.find(a); j = user.find(b)
        seg = user[i + len(a):j].strip() if i >= 0 and j >= 0 else ""
        out[key] = seg[len(helper):].strip() if seg.startswith(helper.strip()) else seg
    return out


def parse_query(text, mx=220):
    """Parse the generated query, salvaging one that hit max_tokens mid-JSON.

    The trained single-query policy writes ~100-word queries, and a fraction run past the response
    budget and never close `<answer>`; dropping those to "" scores the model as if it had generated
    nothing and understates it badly (0.11 vs 0.40 on the MIND test set).
    """
    raw = text or ""; s = raw.find("<answer>")
    if s < 0:
        return ""
    s += len("<answer>"); e = raw.find("</answer>", s); b = raw[s:] if e < 0 else raw[s:e]
    try:
        v = json.loads(b.strip()).get("query", "")
    except Exception:
        m = (re.search(r'"query"\s*:\s*"(.*?)"\s*[},]', b, re.S)
             or re.search(r'"query"\s*:\s*"(.*)', b, re.S))
        v = m.group(1) if m else ""
    if not isinstance(v, str):
        return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(w[:mx]) if len(w) > mx else v.strip()


def ndcg(ranked, t, k):
    if not t:
        return 0.0
    dcg = sum(1 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in t)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(t), k) + 1))
    return dcg / idcg if idcg else 0.0


def mrr(ranked, t):
    for r, n in enumerate(ranked, 1):
        if n in t:
            return 1 / r
    return 0.0


def auc(scores, labels):
    """Impression-level ROC-AUC: fraction of (pos, neg) pairs where pos scores higher.
    scores aligned to labels (1=click, 0=no-click). None if no pos or no neg (undefined)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # rank-sum (Mann-Whitney U) with 0.5 credit for ties
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2
            for k in range(i, j + 1):
                ranks[order[k]] = avg
        i = j + 1
    n_pos = len(pos)
    sum_pos = ranks[labels == 1].sum()
    return (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-ckpt", required=True)
    ap.add_argument("--multi-ckpt", required=True)
    ap.add_argument("--test-glob", default="data/processed/mind_single_query_next1/test-*.parquet")
    ap.add_argument("--max-impr", type=int, default=1500)
    ap.add_argument("--gpu-mem", type=float, default=0.40)
    ap.add_argument("--multi-label", default="multi-intent")
    ap.add_argument("--template-version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--out", default="reports/mind_a2_single_vs_multi.md")
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    rng = np.random.default_rng(42)
    if len(df) > args.max_impr:
        df = df.iloc[rng.choice(len(df), size=args.max_impr, replace=False)].reset_index(drop=True)
    print(f"impressions: {len(df)}", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    SP = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)

    # ---- single model: 1 query per impression (its own prompt) ----
    tok_s = AutoTokenizer.from_pretrained(args.single_ckpt)
    single_prompts = [tok_s.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
                      for _, r in df.iterrows()]
    llm = LLM(model=args.single_ckpt, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=13312, enforce_eager=True, tensor_parallel_size=1)
    single_q = [parse_query(o.outputs[0].text) for o in llm.generate(single_prompts, SP)]
    del llm

    # ---- multi model: 4 intent queries per impression, rebuilt from shared context ----
    tok_m = AutoTokenizer.from_pretrained(args.multi_ckpt)
    multi_items = []  # (row_idx, rendered)
    for idx, (_, r) in enumerate(df.iterrows()):
        u = next(m["content"] for m in r["prompt"] if m["role"] == "user")
        b = ctx_blocks(u)
        for intent in INTENTS:
            msgs = build_messages(intent=intent, template_version=args.template_version,
                                  long_term_history=b["hist"], current_session=b["sess"],
                                  trending_context=b["trend"], zeitgeist_context=b["zeit"], candidate_news=b["cand"])
            multi_items.append((idx, tok_m.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)))
    llm = LLM(model=args.multi_ckpt, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=13312, enforce_eager=True, tensor_parallel_size=1)
    multi_out = llm.generate([m[1] for m in multi_items], SP)
    del llm
    multi_q = {}
    for (idx, _), o in zip(multi_items, multi_out):
        multi_q.setdefault(idx, []).append(parse_query(o.outputs[0].text))

    # ---- embed + score ----
    cache = NewsEmbeddingCache(); ec = EmbeddingClient()
    allq = list(dict.fromkeys([q for q in single_q if q] + [q for v in multi_q.values() for q in v if q]))
    qemb = {}
    for s in range(0, len(allq), 64):
        ch = allq[s:s + 64]
        for q, e in zip(ch, ec.embed([query_input(q) for q in ch])):
            qemb[q] = e.astype(np.float32)

    s_nd10, s_nd5, s_mrr, s_auc = [], [], [], []
    m_nd10, m_nd5, m_mrr, m_auc = [], [], [], []
    for idx, (_, r) in enumerate(df.iterrows()):
        g = r["reward_model"]["ground_truth"]; g = json.loads(g) if isinstance(g, str) else g
        ids, emb = cache.get([str(x) for x in g["candidate_items"]])
        t = set(str(x) for x in g["target_items"]) & set(ids)
        if not ids or not t:
            continue
        labels = np.array([1 if n in t else 0 for n in ids])
        # single
        q = single_q[idx]
        if q and q in qemb:
            sc = emb @ qemb[q]; rk = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
            s_nd10.append(ndcg(rk, t, 10)); s_nd5.append(ndcg(rk, t, 5)); s_mrr.append(mrr(rk, t))
            a = auc(sc, labels); s_auc.append(a) if a is not None else None
        else:
            s_nd10.append(0.0); s_nd5.append(0.0); s_mrr.append(0.0)
        # multi max-pool
        scores = None
        for q in multi_q.get(idx, []):
            if q and q in qemb:
                sc = emb @ qemb[q]; scores = sc if scores is None else np.maximum(scores, sc)
        if scores is not None:
            rk = [ids[j] for j in np.argsort(-scores, kind="mergesort")]
            m_nd10.append(ndcg(rk, t, 10)); m_nd5.append(ndcg(rk, t, 5)); m_mrr.append(mrr(rk, t))
            a = auc(scores, labels); m_auc.append(a) if a is not None else None
        else:
            m_nd10.append(0.0); m_nd5.append(0.0); m_mrr.append(0.0)

    sa, ma = np.mean(s_auc), np.mean(m_auc)
    lines = ["# A2 ablation: single-query vs multi-intent (same口径, union-of-intent-matched-clicks target)", "",
             f"- {len(s_nd10)} impressions, full pool, target = union of intent-matched clicks",
             f"- single = 1 query; multi ({args.multi_label}) = 4 intent queries max-pooled",
             f"- single ckpt: `{args.single_ckpt}`", f"- multi ckpt: `{args.multi_ckpt}`",
             f"- AUC computed impression-level (pos=union targets, neg=other candidates; {len(s_auc)} impr with both)", "",
             "| model | AUC | MRR | nDCG@5 | NDCG@10 |", "|---|---|---|---|---|",
             f"| single-query | {sa:.4f} | {np.mean(s_mrr):.4f} | {np.mean(s_nd5):.4f} | {np.mean(s_nd10):.4f} |",
             f"| multi-intent {args.multi_label} | {ma:.4f} | {np.mean(m_mrr):.4f} | {np.mean(m_nd5):.4f} | {np.mean(m_nd10):.4f} |",
             f"| **Δ (multi−single)** | {ma-sa:+.4f} | {np.mean(m_mrr)-np.mean(s_mrr):+.4f} | {np.mean(m_nd5)-np.mean(s_nd5):+.4f} | {np.mean(m_nd10)-np.mean(s_nd10):+.4f} |",
             "",
             "Interpretation: positive Δ = intent decomposition helps beyond identical context+reward.",
             "Metrics aligned to MIND leaderboard (AUC/MRR/nDCG@5/nDCG@10).",
             ""]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
