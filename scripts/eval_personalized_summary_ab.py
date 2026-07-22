"""Personalized A/B: does an explicit history summary (category %, and within-category
subcategory/brand detail) help beyond the raw history list? Sonnet zero-shot, candidate-pool
retrieval (comparable to v6 Personalized 0.377).

Variants (same rows, same everything else):
  A_current : current prompt (raw history list)
  B_catpct  : prepend a [HISTORY SUMMARY] block with top-category percentages
  C_detail  : B + within-category subcategory/brand/entity detail for the top categories
"""
from __future__ import annotations

import argparse, json, math, re, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
from sft_common import parse_history, ppath, load_config

MARK_A, MARK_B = "[LONG-TERM CLICK HISTORY]", "[CURRENT SESSION]"


def summary_block(hist_ids, cat, subcat, entity_of, detail):
    cats = [cat.get(h, "") for h in hist_ids if cat.get(h, "")]
    n = len(cats)
    if not n:
        return ""
    cc = Counter(cats)
    lines = ["[HISTORY SUMMARY]", "This reader's long-term category mix (share of past clicks):"]
    for c, cnt in cc.most_common(6):
        pct = 100 * cnt / n
        line = f"- {c}: {pct:.0f}%"
        if detail:
            # within-category subcategories + top entities
            subs = Counter(subcat.get(h, "") for h in hist_ids if cat.get(h, "") == c and subcat.get(h, ""))
            ents = Counter(e for h in hist_ids if cat.get(h, "") == c for e in (entity_of.get(h, []) or []))
            sub_txt = ", ".join(s for s, _ in subs.most_common(3))
            ent_txt = ", ".join(e for e, _ in ents.most_common(4))
            extra = []
            if sub_txt:
                extra.append(f"subtypes: {sub_txt}")
            if ent_txt:
                extra.append(f"often: {ent_txt}")
            if extra:
                line += " — " + "; ".join(extra)
        lines.append(line)
    return "\n".join(lines) + "\n\n"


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


def ndcg(ranked, t, k=10):
    if not t:
        return 0.0
    dcg = sum(1 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in t)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(t), k) + 1))
    return dcg / idcg if idcg else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--model", default="us.anthropic.claude-sonnet-4-6")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="reports/mind_personalized_summary_ab.md")
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob("data/processed/mind_candidate_aware_intent_next1_session_v5/test-*.parquet"))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    sub = df[df["_intent"] == "personalized"]
    rng = np.random.default_rng(42)
    sample = sub.loc[rng.choice(sub.index.to_numpy(), size=min(args.n, len(sub)), replace=False)].reset_index(drop=True)
    print(f"personalized rows: {len(sample)}", flush=True)

    cfg = load_config()
    news = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"])).set_index("news_id")
    cat = news["category"].to_dict(); subcat = news["subcategory"].to_dict()
    beh = pd.read_parquet(ppath(cfg["paths"]["behaviors_parquet"])).set_index("impression_id")
    # entity lookup
    try:
        from prepare_mind_semantic_grpo_data import build_entity_lookup
        from sft_common import load_entity_labels
        entity_of = build_entity_lookup(news.reset_index(), load_entity_labels(cfg))
    except Exception:
        entity_of = {}

    variants = ["A_current", "B_catpct", "C_detail"]

    def build_user(base_user, hist_ids, variant):
        if variant == "A_current":
            return base_user
        blk = summary_block(hist_ids, cat, subcat, entity_of, detail=(variant == "C_detail"))
        i = base_user.find(MARK_A)
        return base_user[:i] + blk + base_user[i:]

    tasks = []  # (row_idx, variant, messages)
    for idx, r in sample.iterrows():
        imp = r["extra_info"]["impression_id"]
        raw = beh.loc[imp]; raw = raw.iloc[0] if isinstance(raw, pd.DataFrame) else raw
        hist = [h for h in parse_history(raw["history"]) if h]
        base_msgs = [dict(m) for m in r["prompt"]]
        base_user = next(m["content"] for m in base_msgs if m["role"] == "user")
        sys = next(m["content"] for m in base_msgs if m["role"] == "system")
        for v in variants:
            tasks.append((idx, v, sys, build_user(base_user, hist, v)))

    import boto3
    from botocore.config import Config
    client = boto3.client("bedrock-runtime", region_name=args.region,
                          config=Config(connect_timeout=30, read_timeout=300, retries={"max_attempts": 1}))
    results = {}
    lock = threading.Lock()

    def call(idx, v, sysp, userp):
        delay = 2.0
        for attempt in range(5):
            try:
                resp = client.converse(modelId=args.model, system=[{"text": sysp}],
                                       messages=[{"role": "user", "content": [{"text": userp}]}],
                                       inferenceConfig={"maxTokens": 320, "temperature": 0.0})
                return idx, v, parse_query(resp["output"]["message"]["content"][0]["text"])
            except Exception:
                if attempt == 4:
                    return idx, v, ""
                time.sleep(delay); delay = min(30, delay * 2)
        return idx, v, ""

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(call, *t) for t in tasks]
        done = 0
        for fu in as_completed(futs):
            idx, v, q = fu.result(); results[(idx, v)] = q; done += 1
            if done % 200 == 0:
                print(f"gen {done}/{len(tasks)}", flush=True)

    cache = NewsEmbeddingCache(); ec = EmbeddingClient()
    allq = list(dict.fromkeys(q for q in results.values() if q))
    qemb = {}
    for s in range(0, len(allq), 64):
        ch = allq[s:s + 64]
        for q, e in zip(ch, ec.embed([query_input(q) for q in ch])):
            qemb[q] = np.asarray(e, dtype=np.float32)

    scores = {v: [] for v in variants}
    for idx, r in sample.iterrows():
        g = json.loads(r["reward_model"]["ground_truth"])
        ids, emb = cache.get([str(x) for x in g["candidate_items"]])
        t = set(str(x) for x in g["target_items"]) & set(ids)
        if not ids or not t:
            continue
        for v in variants:
            q = results.get((idx, v), "")
            if not q or q not in qemb:
                scores[v].append(0.0); continue
            sc = emb @ qemb[q]; ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
            scores[v].append(ndcg(ranked, t, 10))

    lines = ["# Personalized history-summary A/B (Sonnet zero-shot, candidate-pool NDCG@10)", "",
             f"- {len(sample)} personalized rows. Reference: our v6 Personalized = 0.377", "",
             "| variant | NDCG@10 |", "|---|---|"]
    for v in variants:
        lines.append(f"| {v} | {np.mean(scores[v]):.4f} |")
    lines += ["", "A_current=raw history list; B_catpct=+category-% summary; C_detail=+within-category subtypes/entities.", ""]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
