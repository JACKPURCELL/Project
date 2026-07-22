"""Three-way history A/B on the candidate-aware task (v3 checkpoint, greedy, dense).

For the SAME impressions, build three long-term-history variants and regenerate the
Personalized/Exploratory prompts (the two intents that depend on history), then score:
  1. hist15  : current 15-item history list
  2. hist50  : 50-item history list (fuller)
  3. profile : a ~300-token Sonnet-generated user profile REPLACING the history list

Session (last 3 clicks) is kept identical in all three — only the long-term block changes.
Trending/Zeitgeist are history-independent so we skip them here.

Sonnet profiles are generated once via Bedrock (cached). Query generation uses the local
v3 checkpoint via vLLM.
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
from mind_candidate_aware_intent_prompt import build_messages
from prepare_mind_semantic_grpo_data import build_entity_lookup, render_items
from sft_common import (parse_history, parse_impressions, ppath, load_config,
                        load_news_lookups, load_entity_labels)

INTENTS = ["personalized", "exploratory"]  # history-dependent intents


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


def recall(ranked, targets, k):
    return len(set(ranked[:k]) & targets) / len(targets) if targets else 0.0


PROFILE_SYS = """You write a concise profile of a news reader's durable interests, for an internal recommender. Summarize what topics, entities, people, sections, and angles this reader repeatedly engages with, based on their full click history. 200-350 words, one flowing paragraph. Name concrete recurring entities and topics (teams, shows, people, places, event types). Do not invent interests not supported by the history. Output only the profile text."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val-glob", default="data/processed/mind_candidate_aware_intent_next1_session_v3/val-*.parquet")
    ap.add_argument("--per-intent", type=int, default=256)
    ap.add_argument("--hist-long", type=int, default=50)
    ap.add_argument("--session-clicks", type=int, default=3)
    ap.add_argument("--history-cap-short", type=int, default=15)
    ap.add_argument("--sonnet-model", default="us.anthropic.claude-sonnet-4-6")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--profile-cache", default="reports/_hist_profiles.jsonl")
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--out", default="reports/mind_history_variants_ab.md")
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.val_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    rng = np.random.default_rng(42)
    picks = []
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        n = min(args.per_intent, len(sub))
        picks.append(sub.loc[rng.choice(sub.index.to_numpy(), size=n, replace=False)])
    sample = pd.concat(picks, ignore_index=True)
    print(f"sampled {len(sample)}: {Counter(sample['_intent'])}", flush=True)

    # need raw behaviors to get FULL history + shared context text
    cfg = load_config()
    news_meta = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"]))
    beh = pd.read_parquet(ppath(cfg["paths"]["behaviors_parquet"])).set_index("impression_id")
    lookups = load_news_lookups(news_meta)
    entity_of = build_entity_lookup(news_meta, load_entity_labels(cfg))
    known = set(news_meta.news_id.astype(str))

    def render_hist(ids, cap):
        return render_items(ids[-cap:], title_of=lookups["title_of"], abstract_of=lookups["abstract_of"],
                            cat_of=lookups["cat_of"], sub_of=lookups["sub_of"], entity_of=entity_of, cap=cap)

    # pull shared context blocks (trending/zeitgeist/candidates/session) straight from the row's user msg
    def blocks(row):
        u = next(m["content"] for m in row["prompt"] if m["role"] == "user")
        def seg(a, b):
            i = u.find(a); j = u.find(b); return u[i:j] if i >= 0 and j >= 0 else ""
        # raw contents after helper line
        def body(a, b, helper):
            s = seg(a, b).replace(a, "").strip()
            return s[len(helper):].strip() if s.startswith(helper) else s
        return {
            "session": body("[CURRENT SESSION]", "[TRENDING CONTEXT]",
                            "The most recent clicks before this impression. The current clicked news is never shown as clicked."),
            "trending": body("[TRENDING CONTEXT]", "[ZEITGEIST CONTEXT]", "Popular topics available before this impression."),
            "zeitgeist": body("[ZEITGEIST CONTEXT]", "[CURRENT IMPRESSION CANDIDATES]", "Burst events and entities available before this impression."),
            "candidates": body("[CURRENT IMPRESSION CANDIDATES]", "[RETRIEVAL DESCRIPTION REQUIREMENTS]",
                               "These are all news articles available for ranking in this impression. Their display numbers are reading aids only,\nnot stable ids. No click labels are shown."),
        }

    # full long-term history ids per impression
    def full_hist(imp):
        raw = beh.loc[imp]
        if isinstance(raw, pd.DataFrame):
            raw = raw.iloc[0]
        h = [n for n in parse_history(raw["history"]) if n in known]
        sess = h[-args.session_clicks:] if len(h) >= args.session_clicks else h
        lt = h[:-args.session_clicks] if len(h) >= args.session_clicks else []
        return lt, sess

    # ---- 1. Sonnet profiles (cached, API) ----
    import boto3
    from botocore.config import Config
    client = boto3.client("bedrock-runtime", region_name=args.region,
                          config=Config(connect_timeout=30, read_timeout=300, retries={"max_attempts": 1}))
    prof_cache = {}
    pc = Path(args.profile_cache)
    if pc.exists():
        for line in pc.open():
            try:
                r = json.loads(line); prof_cache[r["user"]] = r["p"]
            except Exception:
                pass
    lock = threading.Lock()

    def gen_profile(user, lt_ids):
        if user in prof_cache:
            return prof_cache[user]
        hist_text = render_hist(lt_ids, 200)  # give Sonnet up to 200 items to summarize
        msgs = [{"role": "user", "content": [{"text": f"Full click history:\n{hist_text}"}]}]
        delay = 2.0
        for attempt in range(5):
            try:
                r = client.converse(modelId=args.sonnet_model, system=[{"text": PROFILE_SYS}],
                                    messages=msgs, inferenceConfig={"maxTokens": 500, "temperature": 0.0})
                p = r["output"]["message"]["content"][0]["text"].strip()
                with lock:
                    with pc.open("a") as f:
                        f.write(json.dumps({"user": user, "p": p}) + "\n")
                return p
            except Exception:
                if attempt == 4:
                    return ""
                time.sleep(delay); delay = min(30, delay * 2)
        return ""

    # unique users in sample
    rows = []
    for _, r in sample.iterrows():
        imp = r["extra_info"]["impression_id"]
        lt, sess = full_hist(imp)
        rows.append((r, imp, lt, sess))
    users = {}
    for r, imp, lt, sess in rows:
        users[r["extra_info"]["user_id"]] = lt
    todo = {u: lt for u, lt in users.items() if u not in prof_cache}
    print(f"generating {len(todo)} Sonnet profiles ({len(users)-len(todo)} cached)...", flush=True)
    if todo:
        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = {ex.submit(gen_profile, u, lt): u for u, lt in todo.items()}
            done = 0
            for fu in as_completed(futs):
                try:
                    fu.result(timeout=120)
                except Exception:
                    pass
                done += 1
                if done % 50 == 0:
                    print(f"profiles {done}/{len(todo)}", flush=True)
    # ensure every user has a profile entry (cache-read; empty string if generation failed)
    for u in users:
        prof_cache.setdefault(u, "")

    # ---- 2. build 3 prompt variants per row ----
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)

    variants = ["hist15", "hist50", "profile"]
    gen_items = []  # (variant, row_idx, rendered)
    for idx, (r, imp, lt, sess) in enumerate(rows):
        intent = r["_intent"]
        blk = blocks(r)
        sess_text = render_hist(sess, args.session_clicks)
        for var in variants:
            if var == "hist15":
                ht = render_hist(lt, args.history_cap_short)
            elif var == "hist50":
                ht = render_hist(lt, args.hist_long)
            else:
                ht = prof_cache.get(r["extra_info"]["user_id"], "") or "none"
            msgs = build_messages(intent=intent, template_version="v2",
                                  long_term_history=ht, current_session=sess_text,
                                  trending_context=blk["trending"], zeitgeist_context=blk["zeitgeist"],
                                  candidate_news=blk["candidates"])
            gen_items.append((var, idx, tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)))

    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=9600, enforce_eager=True, tensor_parallel_size=1)
    out = llm.generate([g[2] for g in gen_items], SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    del llm
    qmap = {}
    for (var, idx, _), o in zip(gen_items, out):
        qmap[(var, idx)] = parse_query(o.outputs[0].text)

    # ---- 3. score ----
    cacheN = NewsEmbeddingCache()
    ec = EmbeddingClient()
    allq = list(dict.fromkeys(q for q in qmap.values() if q))
    qemb = {}
    for s in range(0, len(allq), 64):
        ch = allq[s:s + 64]
        for q, e in zip(ch, ec.embed([query_input(q) for q in ch])):
            qemb[q] = e.astype(np.float32)

    res = {v: defaultdict(list) for v in variants}
    for idx, (r, imp, lt, sess) in enumerate(rows):
        intent = r["_intent"]
        g = r["reward_model"]["ground_truth"]
        g = json.loads(g) if isinstance(g, str) else g
        cand = [str(x) for x in g["candidate_items"]]
        tset = set(str(x) for x in g["target_items"])
        ids, emb = cacheN.get(cand)
        t = tset & set(ids)
        if not ids or not t:
            continue
        for var in variants:
            q = qmap.get((var, idx), "")
            if not q or q not in qemb:
                res[var][intent].append(0.0); continue
            sc = emb @ qemb[q]
            ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
            res[var][intent].append(ndcg(ranked, t, 10))

    lines = ["# History-variant A/B (v3 checkpoint, greedy, dense) — Personalized & Exploratory", "",
             f"- {len(sample)} rows ({args.per_intent}/intent). Only the LONG-TERM history block changes; session identical.",
             f"- hist15 = current cap; hist50 = {args.hist_long} items; profile = Sonnet ~300-tok user profile replacing history.", "",
             "| intent | hist15 | hist50 | profile |", "|---|---|---|---|"]
    for it in INTENTS:
        row = [np.mean(res[v][it]) if res[v][it] else float("nan") for v in variants]
        lines.append(f"| {it} | {row[0]:.4f} | {row[1]:.4f} | {row[2]:.4f} |")
    macro = [np.mean([np.mean(res[v][it]) for it in INTENTS]) for v in variants]
    lines.append(f"| **avg** | {macro[0]:.4f} | {macro[1]:.4f} | {macro[2]:.4f} |")
    lines += ["", "Reference (same protocol, current model): Personalized 0.369, Exploratory 0.377; Sonnet zero-shot Exploratory 0.459.", ""]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
