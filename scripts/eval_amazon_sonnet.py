"""Amazon multi-intent — Sonnet zero-shot baseline (same prompts, full-catalog retrieval).

Sonnet generates the query via Bedrock (no GPU); same NDCG@{10,50,100,500} + Recall@K as the
trained-model eval. Comparable to reports/amazon_multi_intent_step400.md.
"""
from __future__ import annotations

import argparse, json, math, re, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd

from amazon_qwen_embedding import EmbeddingClient, ProductEmbeddingCache, query_input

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
    ap.add_argument("--test-glob", default="data/processed/amazon_multi_intent/test-*.parquet")
    ap.add_argument("--model", default="us.anthropic.claude-sonnet-4-6")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--per-intent", type=int, default=512)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cache", default="reports/_amazon_sonnet_cache.jsonl")
    ap.add_argument("--out", default="reports/amazon_sonnet.md")
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    rng = np.random.default_rng(42)
    picks = []
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        picks.append(sub.loc[rng.choice(sub.index.to_numpy(), size=min(args.per_intent, len(sub)), replace=False)])
    sample = pd.concat(picks, ignore_index=True)
    print(f"sampled {len(sample)}: {Counter(sample['_intent'])}", flush=True)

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

    def gen(i, row):
        key = f"{row['extra_info']['user_id']}_{row['_intent']}_{row['extra_info']['target_item']}"
        if key in cache:
            return i, cache[key]
        msgs = [dict(m) for m in row["prompt"]]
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
                return i, q
            except Exception:
                if attempt == 4:
                    return i, ""
                time.sleep(delay); delay = min(30, delay * 2)
        return i, ""

    queries = [""] * len(sample)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(gen, i, r) for i, (_, r) in enumerate(sample.iterrows())]
        done = 0
        for fu in as_completed(futs):
            i, q = fu.result(); queries[i] = q; done += 1
            if done % 200 == 0:
                print(f"sonnet gen {done}/{len(sample)}", flush=True)

    cacheN = ProductEmbeddingCache(); ec = EmbeddingClient()
    valid = [(i, q) for i, q in enumerate(queries) if q]
    qemb = {}
    for s in range(0, len(valid), 64):
        ch = valid[s:s + 64]
        for (i, _), e in zip(ch, ec.embed([query_input(q) for _, q in ch])):
            qemb[i] = np.asarray(e, dtype=np.float32)

    KS = [10, 50, 100, 500]
    nd = {it: defaultdict(list) for it in INTENTS}
    rc = {it: defaultdict(list) for it in INTENTS}
    ranks = defaultdict(list)
    emb = np.asarray(cacheN.embeddings, dtype=np.float32)
    for i, (_, r) in enumerate(sample.iterrows()):
        it = r["_intent"]; g = json.loads(r["reward_model"]["ground_truth"])
        ti = cacheN.target_index(str(g["target_item"]))
        if ti is None:
            continue
        if i not in qemb:
            for k in KS:
                nd[it][k].append(0.0); rc[it][k].append(0.0)
            ranks[it].append(len(emb)); continue
        scores = emb @ qemb[i]; pos = float(scores[ti]); rank = 1 + int(np.count_nonzero(scores > pos))
        ranks[it].append(rank)
        for k in KS:
            nd[it][k].append(1.0 / math.log2(rank + 1) if rank <= k else 0.0)
            rc[it][k].append(1.0 if rank <= k else 0.0)

    lines = [f"# Amazon multi-intent — Sonnet zero-shot ({args.model})", "",
             f"- {args.per_intent}/intent, full ~{len(emb)} catalog", "",
             "| intent | N@10 | N@50 | N@100 | N@500 | R@100 | R@500 | rank | n |",
             "|---|---|---|---|---|---|---|---|---|"]
    macro = {k: [] for k in KS}
    for it in INTENTS:
        if not ranks[it]:
            continue
        for k in KS:
            macro[k].append(np.mean(nd[it][k]))
        lines.append(f"| {it} | {np.mean(nd[it][10]):.4f} | {np.mean(nd[it][50]):.4f} | {np.mean(nd[it][100]):.4f} | "
                     f"{np.mean(nd[it][500]):.4f} | {np.mean(rc[it][100]):.3f} | {np.mean(rc[it][500]):.3f} | "
                     f"{np.median(ranks[it]):.0f} | {len(ranks[it])} |")
    lines.append(f"| **MACRO** | {np.mean(macro[10]):.4f} | {np.mean(macro[50]):.4f} | {np.mean(macro[100]):.4f} | {np.mean(macro[500]):.4f} | | | | |")
    lines += ["", "Trained model ref: reports/amazon_multi_intent_step400.md (MACRO N@10 0.039 / N@100 0.060 / N@500 0.079)", ""]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
