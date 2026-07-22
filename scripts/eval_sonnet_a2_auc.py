"""Sonnet A2-口径 AUC: both multi (4 intent queries max-pool) and single (1 query).

Same A2口径 as eval_a2_single_vs_multi.py: union-of-intent-matched-clicks target, full pool,
impression-level AUC/MRR/nDCG. Sonnet generates queries via Bedrock (no GPU). Comparable to
v5 (AUC 0.631) and base-single (0.598) from the base A2 run.
"""
from __future__ import annotations

import argparse, json, math, re, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
from mind_candidate_aware_intent_prompt import (
    build_messages, build_single_messages,
)

INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]
CTX = [("hist", "[LONG-TERM CLICK HISTORY]", "[CURRENT SESSION]", "Older clicked news, excluding the current session."),
       ("sess", "[CURRENT SESSION]", "[TRENDING CONTEXT]", "The most recent clicks before this impression. The current clicked news is never shown as clicked."),
       ("trend", "[TRENDING CONTEXT]", "[ZEITGEIST CONTEXT]", "Popular topics available before this impression."),
       ("zeit", "[ZEITGEIST CONTEXT]", "[CURRENT IMPRESSION CANDIDATES]", "Burst events and entities available before this impression."),
       ("cand", "[CURRENT IMPRESSION CANDIDATES]", "[RETRIEVAL DESCRIPTION REQUIREMENTS]", "These are all news articles available for ranking in this impression. Their display numbers are reading aids only,\nnot stable ids. No click labels are shown.")]


def ctx_blocks(user):
    out = {}
    for key, a, b, helper in CTX:
        i = user.find(a); j = user.find(b)
        seg = user[i + len(a):j].strip() if i >= 0 and j >= 0 else ""
        out[key] = seg[len(helper):].strip() if seg.startswith(helper.strip()) else seg
    return out


def parse_query(text, mx=220):
    raw = text or ""; s = raw.find("<answer>")
    if s < 0:
        m = re.search(r'\{"query"\s*:\s*"(.*?)"', raw, re.S)
        v = m.group(1) if m else ""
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
    pos = scores[labels == 1]; neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    s = scores[order]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2
            for k in range(i, j + 1):
                ranks[order[k]] = avg
        i = j + 1
    n_pos = len(pos)
    return (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-glob", default="data/processed/mind_single_query_next1/test-*.parquet")
    ap.add_argument("--model", default="us.anthropic.claude-sonnet-4-6")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--max-impr", type=int, default=500)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cache", default="reports/_sonnet_a2_cache.jsonl")
    ap.add_argument("--out", default="reports/mind_sonnet_a2_auc.md")
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    rng = np.random.default_rng(42)
    if len(df) > args.max_impr:
        df = df.iloc[rng.choice(len(df), size=args.max_impr, replace=False)].reset_index(drop=True)
    print(f"impressions: {len(df)}", flush=True)

    # build prompts: single-query prompt is already in each row; rebuild 4 intent prompts from context
    tasks = []  # (imp_idx, kind, messages)  kind in {single, personalized,...}
    for idx, (_, r) in enumerate(df.iterrows()):
        tasks.append((idx, "single", [dict(m) for m in r["prompt"]]))
        u = next(m["content"] for m in r["prompt"] if m["role"] == "user")
        b = ctx_blocks(u)
        for it in INTENTS:
            tasks.append((idx, it, build_messages(intent=it, template_version="v2",
                          long_term_history=b["hist"], current_session=b["sess"],
                          trending_context=b["trend"], zeitgeist_context=b["zeit"], candidate_news=b["cand"])))

    import boto3
    from botocore.config import Config
    client = boto3.client("bedrock-runtime", region_name=args.region,
                          config=Config(connect_timeout=30, read_timeout=300, retries={"max_attempts": 1}))
    cache = {}
    cp = Path(args.cache)
    if cp.exists():
        for line in cp.open():
            try:
                r = json.loads(line); cache[r["k"]] = r["q"]
            except Exception:
                pass
    lock = threading.Lock()

    def call(idx, kind, msgs):
        key = f"{df.iloc[idx]['extra_info']['impression_id']}_{kind}"
        if key in cache:
            return idx, kind, cache[key]
        system = "\n\n".join(str(m["content"]) for m in msgs if m["role"] == "system")
        conv = [{"role": str(m["role"]), "content": [{"text": str(m["content"])}]} for m in msgs if m["role"] != "system"]
        delay = 2.0
        for attempt in range(5):
            try:
                resp = client.converse(modelId=args.model, system=[{"text": system}], messages=conv,
                                       inferenceConfig={"maxTokens": 320, "temperature": 0.0})
                q = parse_query(resp["output"]["message"]["content"][0]["text"])
                with lock:
                    with cp.open("a") as f:
                        f.write(json.dumps({"k": key, "q": q}) + "\n")
                return idx, kind, q
            except Exception:
                if attempt == 4:
                    return idx, kind, ""
                time.sleep(delay); delay = min(30, delay * 2)
        return idx, kind, ""

    results = {}  # (idx, kind) -> query
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(call, i, k, m) for i, k, m in tasks]
        done = 0
        for fu in as_completed(futs):
            i, k, q = fu.result(); results[(i, k)] = q
            done += 1
            if done % 200 == 0:
                print(f"sonnet gen {done}/{len(tasks)}", flush=True)

    # embed
    cacheN = NewsEmbeddingCache(); ec = EmbeddingClient()
    allq = list(dict.fromkeys(q for q in results.values() if q))
    qemb = {}
    for s in range(0, len(allq), 64):
        ch = allq[s:s + 64]
        for q, e in zip(ch, ec.embed([query_input(q) for q in ch])):
            qemb[q] = e.astype(np.float32)

    m_auc, m_mrr, m_nd5, m_nd10 = [], [], [], []
    s_auc, s_mrr, s_nd5, s_nd10 = [], [], [], []
    for idx, (_, r) in enumerate(df.iterrows()):
        g = r["reward_model"]["ground_truth"]; g = json.loads(g) if isinstance(g, str) else g
        ids, emb = cacheN.get([str(x) for x in g["candidate_items"]])
        t = set(str(x) for x in g["target_items"]) & set(ids)
        if not ids or not t:
            continue
        labels = np.array([1 if n in t else 0 for n in ids])
        # multi max-pool
        scores = None
        for it in INTENTS:
            q = results.get((idx, it), "")
            if q and q in qemb:
                sc = emb @ qemb[q]; scores = sc if scores is None else np.maximum(scores, sc)
        if scores is not None:
            rk = [ids[j] for j in np.argsort(-scores, kind="mergesort")]
            m_nd10.append(ndcg(rk, t, 10)); m_nd5.append(ndcg(rk, t, 5)); m_mrr.append(mrr(rk, t))
            a = auc(scores, labels); m_auc.append(a) if a is not None else None
        # single
        q = results.get((idx, "single"), "")
        if q and q in qemb:
            sc = emb @ qemb[q]; rk = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
            s_nd10.append(ndcg(rk, t, 10)); s_nd5.append(ndcg(rk, t, 5)); s_mrr.append(mrr(rk, t))
            a = auc(sc, labels); s_auc.append(a) if a is not None else None

    lines = ["# Sonnet A2-口径 AUC (union target, full pool)", "",
             f"- {len(df)} impressions | metrics aligned to MIND (AUC/MRR/nDCG@5/nDCG@10)", "",
             "| model | AUC | MRR | nDCG@5 | NDCG@10 |", "|---|---|---|---|---|",
             f"| Sonnet multi (4-query max-pool) | {np.mean(m_auc):.4f} | {np.mean(m_mrr):.4f} | {np.mean(m_nd5):.4f} | {np.mean(m_nd10):.4f} |",
             f"| Sonnet single (1 query) | {np.mean(s_auc):.4f} | {np.mean(s_mrr):.4f} | {np.mean(s_nd5):.4f} | {np.mean(s_nd10):.4f} |",
             "",
             "Reference (base A2 run, 600 impr): v5 multi AUC 0.6314 / base-single AUC 0.5980.",
             ""]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
