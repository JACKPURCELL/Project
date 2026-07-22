"""Zero-train A/B: does telling the Personalized prompt to pick the stable interest
that matches the CURRENT SESSION direction raise NDCG?

Root cause found: step-380 Personalized queries are already focused (news-headline
style, no hedging) but the model bets on the WRONG one of the user's several stable
interests. Session may disambiguate which stable interest is active this turn.

OLD = current Personalized prompt (choose stable interest freely).
NEW = same, plus an objective clause: among the user's recurring interests, prefer the
one whose topic the CURRENT SESSION is currently on.
Both generated greedily from step-380, scored with dense retrieval.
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

OBJ_MARK = "[INTENT OBJECTIVE]"
HIST_MARK = "[LONG-TERM CLICK HISTORY]"

NEW_OBJ = """[INTENT OBJECTIVE]
Read the LONG-TERM CLICK HISTORY and the CURRENT SESSION together. The user has several recurring interests; the one that matters this turn is the recurring interest whose topic the CURRENT SESSION is currently on. Pick that single interest and describe the one candidate story that continues it, using its concrete topics and named entities. Do not blend multiple interests, and do not switch to a topic the session is not on.

"""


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


def rewrite_obj(user_content):
    i = user_content.find(OBJ_MARK)
    j = user_content.find(HIST_MARK)
    if i < 0 or j < 0 or j < i:
        return user_content
    return user_content[:i] + NEW_OBJ + user_content[j:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val-glob", default="data/processed/mind_candidate_aware_intent_next1_session_v2/val-*.parquet")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--out", default="reports/mind_personalized_session_ab.md")
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.val_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    pers = df[df["_intent"] == "personalized"]
    rng = np.random.default_rng(42)
    idx = rng.choice(pers.index.to_numpy(), size=min(args.n, len(pers)), replace=False)
    sample = pers.loc[idx].reset_index(drop=True)
    print(f"personalized rows: {len(sample)}")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)

    def render(msgs):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    old_p, new_p = [], []
    for _, r in sample.iterrows():
        msgs = [dict(m) for m in r["prompt"]]
        old_p.append(render(msgs))
        nm = [dict(m) for m in msgs]
        for m in nm:
            if m["role"] == "user":
                m["content"] = rewrite_obj(m["content"])
        new_p.append(render(nm))

    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=9600, enforce_eager=True, tensor_parallel_size=1)
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384)
    gen = llm.generate(old_p + new_p, sp)
    n = len(old_p)
    oldq = [parse_query(g.outputs[0].text) for g in gen[:n]]
    newq = [parse_query(g.outputs[0].text) for g in gen[n:]]
    del llm

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()

    def emb_all(qs):
        valid = [(i, q) for i, q in enumerate(qs) if q]
        out = {}
        for s in range(0, len(valid), 64):
            ch = valid[s:s + 64]
            es = client.embed([query_input(q) for _, q in ch])
            for (i, _), e in zip(ch, es):
                out[i] = e.astype(np.float32)
        return out

    oe, ne = emb_all(oldq), emb_all(newq)

    def score(qs, qe):
        nd, r5 = [], []
        for i, (_, r) in enumerate(sample.iterrows()):
            g = r["reward_model"]["ground_truth"]
            g = json.loads(g) if isinstance(g, str) else g
            cand = [str(x) for x in g["candidate_items"]]
            tset = set(str(x) for x in g["target_items"])
            ids, emb = cache.get(cand)
            t = tset & set(ids)
            if not ids or not t:
                continue
            if not qs[i] or i not in qe:
                nd.append(0.0)
                r5.append(0.0)
                continue
            sc = emb @ qe[i]
            ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
            nd.append(ndcg(ranked, t, 10))
            r5.append(recall(ranked, t, 5))
        return np.mean(nd), np.mean(r5), len(nd)

    o_nd, o_r5, no = score(oldq, oe)
    n_nd, n_r5, nn = score(newq, ne)

    lines = [
        "# Personalized session-disambiguation A/B",
        "",
        f"- Checkpoint: `{args.checkpoint}`",
        f"- {no} personalized val rows, greedy, dense retrieval",
        "- OLD = current prompt. NEW = objective adds 'pick the recurring interest the current session is on'.",
        "",
        "| variant | NDCG@10 | Recall@5 |",
        "|---|---|---|",
        f"| OLD | {o_nd:.4f} | {o_r5:.4f} |",
        f"| NEW (session-disambig) | {n_nd:.4f} | {n_r5:.4f} |",
        f"| delta | {n_nd-o_nd:+.4f} | {n_r5-o_r5:+.4f} |",
        "",
    ]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
