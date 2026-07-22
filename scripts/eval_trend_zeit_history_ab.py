"""Zero-train A/B: does telling Trending/Zeitgeist to use history+session to pick WHICH
hot/burst story this user clicks raise NDCG?

Current objectives: Trending says "judge by collective popularity, NOT personal history";
Zeitgeist ignores the user entirely. Hypothesis: the target is the hot/burst story THIS
user picks, and history/session disambiguates which one.

OLD = current objective. NEW = "among the trending/burst stories, pick the one matching
this user's history/session interests." v3 checkpoint, greedy, dense NDCG@10.
"""
from __future__ import annotations

import argparse, json, math, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input

INTENTS = ["trending", "zeitgeist"]
OBJ_MARK = "[INTENT OBJECTIVE]"
HIST_MARK = "[LONG-TERM CLICK HISTORY]"

NEW_OBJ = {
    "trending": (
        "[INTENT OBJECTIVE]\n"
        "Look at the TRENDING CONTEXT (the broadly-popular stories right now) together with this reader's "
        "LONG-TERM CLICK HISTORY and CURRENT SESSION. Several stories are trending; this reader will click the "
        "trending story that matches their own interests. Pick that single story and describe it using its "
        "concrete entities and specifics. Use popularity to narrow the field and the reader's history/session to "
        "choose which popular story is theirs.\n\n"
    ),
    "zeitgeist": (
        "[INTENT OBJECTIVE]\n"
        "Look at the ZEITGEIST CONTEXT (the fast-emerging burst events/entities) together with this reader's "
        "LONG-TERM CLICK HISTORY and CURRENT SESSION. Several events are surging; this reader will click the "
        "breaking story whose topic or entities match their own interests. Pick that single story and describe it "
        "using its concrete entities, locations, and organizations. Use the burst signal to narrow the field and "
        "the reader's history/session to choose which breaking story is theirs.\n\n"
    ),
}


def rewrite(user, intent):
    i = user.find(OBJ_MARK); j = user.find(HIST_MARK)
    if i < 0 or j < 0 or j < i:
        return user
    return user[:i] + NEW_OBJ[intent] + user[j:]


def pq(text, mx=220):
    raw = text or ""; s = raw.find("<answer>")
    if s < 0: return ""
    s += 8; e = raw.find("</answer>", s); b = raw[s:] if e < 0 else raw[s:e]
    try: obj = json.loads(b.strip())
    except Exception: return ""
    v = obj.get("query") if isinstance(obj, dict) else ""
    if not isinstance(v, str) or not v.strip(): return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(w[:mx]) if len(w) > mx else v.strip()


def ndcg(ranked, t, k=10):
    if not t: return 0.0
    dcg = sum(1/math.log2(r+1) for r, n in enumerate(ranked[:k], 1) if n in t)
    idcg = sum(1/math.log2(r+1) for r in range(1, min(len(t), k)+1)); return dcg/idcg if idcg else 0.0


def recall(ranked, t, k):
    return len(set(ranked[:k]) & t)/len(t) if t else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/mind_candidate_aware_intent_next1_session_v3_400step/global_step_380/actor/merged_hf")
    ap.add_argument("--val-glob", default="data/processed/mind_candidate_aware_intent_next1_session_v3/val-*.parquet")
    ap.add_argument("--per-intent", type=int, default=256)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--out", default="reports/mind_trend_zeit_history_ab.md")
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
                m["content"] = rewrite(m["content"], r["_intent"])
        new_p.append(render(nm))

    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=9600, enforce_eager=True, tensor_parallel_size=1)
    gen = llm.generate(old_p + new_p, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    n = len(old_p)
    oldq = [pq(g.outputs[0].text) for g in gen[:n]]
    newq = [pq(g.outputs[0].text) for g in gen[n:]]
    del llm

    cache = NewsEmbeddingCache(); ec = EmbeddingClient()
    def emb_all(qs):
        valid = [(i, q) for i, q in enumerate(qs) if q]; out = {}
        for s in range(0, len(valid), 64):
            ch = valid[s:s+64]
            for (i, _), e in zip(ch, ec.embed([query_input(q) for _, q in ch])): out[i] = e.astype(np.float32)
        return out
    oe, ne = emb_all(oldq), emb_all(newq)

    def sc(qs, qe):
        nd = defaultdict(list); r5 = defaultdict(list)
        for i, (_, r) in enumerate(sample.iterrows()):
            it = r["_intent"]; g = r["reward_model"]["ground_truth"]; g = json.loads(g) if isinstance(g, str) else g
            ids, emb = cache.get([str(x) for x in g["candidate_items"]]); t = set(str(x) for x in g["target_items"]) & set(ids)
            if not ids or not t: continue
            if not qs[i] or i not in qe: nd[it].append(0.0); r5[it].append(0.0); continue
            s = emb @ qe[i]; ranked = [ids[j] for j in np.argsort(-s, kind="mergesort")]
            nd[it].append(ndcg(ranked, t)); r5[it].append(recall(ranked, t, 5))
        return nd, r5
    ond, or5 = sc(oldq, oe); nnd, nr5 = sc(newq, ne)

    lines = ["# Trending/Zeitgeist × history-disambiguation A/B (v3, greedy, dense)", "",
             f"- {len(sample)} rows ({args.per_intent}/intent). NEW objective: pick the hot/burst story matching the user's history/session.", "",
             "| intent | OLD NDCG | NEW NDCG | delta | OLD R@5 | NEW R@5 |", "|---|---|---|---|---|---|"]
    for it in INTENTS:
        o, nn = np.mean(ond[it]), np.mean(nnd[it])
        lines.append(f"| {it} | {o:.4f} | {nn:.4f} | {nn-o:+.4f} | {np.mean(or5[it]):.4f} | {np.mean(nr5[it]):.4f} |")
    oa = np.mean([np.mean(ond[it]) for it in INTENTS]); na = np.mean([np.mean(nnd[it]) for it in INTENTS])
    lines.append(f"| **avg** | {oa:.4f} | {na:.4f} | {na-oa:+.4f} | | |")
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
