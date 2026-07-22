"""Sonnet baseline on the candidate-aware test set — SAME prompts as our trained model,
generation via Bedrock instead of the trained Qwen policy.

Answers: how well does a strong general LLM (zero-shot) write intent-conditioned
retrieval queries on our task, vs our RL-trained 4B policy? Same per-intent 512 balanced
sample, same dense scoring, same NDCG@10/Recall metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input

INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]


def parse_query(text, max_tokens=220):
    raw = text or ""
    s = raw.find("<answer>")
    if s < 0:
        # Sonnet may answer without tags; try raw JSON
        m = re.search(r'\{"query"\s*:\s*"(.*?)"\s*\}', raw, re.S)
        if m:
            v = m.group(1).strip()
            w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
            return " ".join(w[:max_tokens]) if len(w) > max_tokens else v
        return ""
    s += len("<answer>")
    e = raw.find("</answer>", s)
    b = raw[s:] if e < 0 else raw[s:e]
    try:
        obj = json.loads(b.strip())
    except Exception:
        m = re.search(r'"query"\s*:\s*"(.*?)"\s*\}', b, re.S)
        if not m:
            return ""
        v = m.group(1).strip()
        w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
        return " ".join(w[:max_tokens]) if len(w) > max_tokens else v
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


def recall(ranked, targets, k):
    return len(set(ranked[:k]) & targets) / len(targets) if targets else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-glob", required=True)
    ap.add_argument("--model", default="us.anthropic.claude-sonnet-4-6")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--per-intent", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cache", default="reports/_sonnet_testset_cache.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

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

    import boto3
    from botocore.config import Config

    cache_path = Path(args.cache)
    cache = {}
    if cache_path.exists():
        for line in cache_path.open():
            try:
                r = json.loads(line)
                cache[r["key"]] = r["q"]
            except Exception:
                pass
    lock = threading.Lock()
    client = boto3.client("bedrock-runtime", region_name=args.region,
                          config=Config(connect_timeout=30, read_timeout=300, retries={"max_attempts": 1}))

    def call(msgs, max_tokens, retries=5):
        system = "\n\n".join(str(m["content"]) for m in msgs if m["role"] == "system")
        conv = [{"role": str(m["role"]), "content": [{"text": str(m["content"])}]}
                for m in msgs if m["role"] != "system"]
        delay = 2.0
        for attempt in range(retries):
            try:
                r = client.converse(modelId=args.model, system=[{"text": system}], messages=conv,
                                    inferenceConfig={"maxTokens": int(max_tokens), "temperature": 0.0})
                return r["output"]["message"]["content"][0]["text"]
            except Exception as exc:
                if attempt + 1 == retries:
                    raise
                time.sleep(delay); delay = min(30.0, delay * 2)
        return ""

    def gen_one(i, row):
        key = f"{row['extra_info']['impression_id']}_{row['_intent']}"
        if key in cache:
            return i, cache[key]
        msgs = [dict(m) for m in row["prompt"]]
        raw = call(msgs, args.max_tokens)
        q = parse_query(raw)
        with lock:
            with cache_path.open("a") as f:
                f.write(json.dumps({"key": key, "q": q}) + "\n")
        return i, q

    queries = [""] * len(sample)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(gen_one, i, r): i for i, (_, r) in enumerate(sample.iterrows())}
        done = 0
        for fu in as_completed(futs):
            i, q = fu.result()
            queries[i] = q
            done += 1
            if done % 100 == 0:
                print(f"sonnet gen {done}/{len(sample)}", flush=True)

    cacheN = NewsEmbeddingCache()
    emb_client = EmbeddingClient()
    valid = [(i, q) for i, q in enumerate(queries) if q]
    qemb = {}
    for s in range(0, len(valid), 64):
        ch = valid[s:s + 64]
        for (i, _), e in zip(ch, emb_client.embed([query_input(q) for _, q in ch])):
            qemb[i] = e.astype(np.float32)

    nd = defaultdict(list); r5 = defaultdict(list); r10 = defaultdict(list); pok = defaultdict(list); qlen = defaultdict(list)
    true_freq = Counter(df["_intent"])
    for i, (_, r) in enumerate(sample.iterrows()):
        it = r["_intent"]
        g = r["reward_model"]["ground_truth"]
        g = json.loads(g) if isinstance(g, str) else g
        cand = [str(x) for x in g["candidate_items"]]
        tset = set(str(x) for x in g["target_items"])
        ids, emb = cacheN.get(cand)
        t = tset & set(ids)
        if not ids or not t:
            continue
        pok[it].append(1.0 if queries[i] else 0.0)
        if not queries[i] or i not in qemb:
            nd[it].append(0.0); r5[it].append(0.0); r10[it].append(0.0); continue
        sc = emb @ qemb[i]
        ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
        nd[it].append(ndcg(ranked, t, 10)); r5[it].append(recall(ranked, t, 5)); r10[it].append(recall(ranked, t, 10))
        qlen[it].append(len(queries[i].split()))

    lines = [f"# Sonnet baseline (test set, same v3 prompts) — {args.model}", "",
             f"- {args.per_intent}/intent balanced, greedy(temp 0), dense retrieval, SAME candidate-aware prompts as trained model", "",
             "| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |",
             "|---|---|---|---|---|---|---|"]
    macro = []; nat_num = 0.0; nat_den = 0
    for it in INTENTS:
        if not nd[it]:
            continue
        m = np.mean(nd[it]); macro.append(m)
        lines.append(f"| {it} | {m:.4f} | {np.mean(r5[it]):.4f} | {np.mean(r10[it]):.4f} | {np.mean(pok[it]):.3f} | {np.mean(qlen[it]) if qlen[it] else 0:.0f} | {len(nd[it])} |")
        nat_num += m * true_freq[it]; nat_den += true_freq[it]
    lines.append(f"| **MACRO (bal)** | {np.mean(macro):.4f} | | | | | |")
    lines.append(f"| **NDCG (nat-freq wtd)** | {nat_num/nat_den:.4f} | | | | | |")
    lines += ["", "## vs our trained 4B policy (v3 step380, same protocol)",
              "- Ours: pers 0.369 / expl 0.377 / tren 0.465 / zeit 0.387 / MACRO 0.399 / nat 0.412", ""]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
