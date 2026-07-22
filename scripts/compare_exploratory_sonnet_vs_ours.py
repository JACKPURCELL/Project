"""Side-by-side Exploratory query comparison: Sonnet (cached) vs our v3 model.

Same Exploratory test impressions (seed-42 512 sample). Generate ours with vLLM, pull
Sonnet from the testset cache, score both per-query (dense NDCG@10), and dump the largest
Sonnet-minus-ours gaps with the actual query text + the true target news, so we can see
WHAT Sonnet writes better.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input, default_news_meta

CKPT = "checkpoints/mind_candidate_aware_intent_next1_session_v3_400step/global_step_380/actor/merged_hf"
TESTGLOB = "data/processed/mind_candidate_aware_intent_next1_session_v3/test-*.parquet"
SONNET_CACHE = "reports/_sonnet_testset_cache.jsonl"


def parse_query(text, max_tokens=220):
    raw = text or ""
    s = raw.find("<answer>")
    if s < 0:
        m = re.search(r'\{"query"\s*:\s*"(.*?)"\s*\}', raw, re.S)
        return m.group(1).strip() if m else ""
    s += len("<answer>")
    e = raw.find("</answer>", s)
    b = raw[s:] if e < 0 else raw[s:e]
    try:
        obj = json.loads(b.strip())
        v = obj.get("query", "")
    except Exception:
        m = re.search(r'"query"\s*:\s*"(.*?)"\s*\}', b, re.S)
        v = m.group(1) if m else ""
    if not isinstance(v, str):
        return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(w[:max_tokens]) if len(w) > max_tokens else v.strip()


def ndcg(ranked, targets, k=10):
    if not targets:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in targets)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(targets), k) + 1))
    return dcg / idcg if idcg else 0.0


def main():
    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(TESTGLOB))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    sub = df[df["_intent"] == "exploratory"]
    rng = np.random.default_rng(42)
    idx = rng.choice(sub.index.to_numpy(), size=min(512, len(sub)), replace=False)
    sample = sub.loc[idx].reset_index(drop=True)
    print(f"exploratory rows: {len(sample)}")

    sonnet = {}
    for line in open(SONNET_CACHE):
        r = json.loads(line)
        sonnet[r["key"]] = r["q"]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(CKPT)
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
               for _, r in sample.iterrows()]
    llm = LLM(model=CKPT, dtype="bfloat16", gpu_memory_utilization=0.35, max_model_len=9600,
              enforce_eager=True, tensor_parallel_size=1)
    gen = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    ours = [parse_query(g.outputs[0].text) for g in gen]
    del llm

    cache = NewsEmbeddingCache()
    ec = EmbeddingClient()
    meta = default_news_meta().set_index("news_id")

    def title(nid):
        nid = str(nid)
        if nid in meta.index:
            m = meta.loc[nid]
            return f"[{m.get('category','')}/{m.get('subcategory','')}] {str(m.get('title',''))[:60]}"
        return "?"

    # collect all queries, embed
    recs = []
    allq = []
    for i, (_, r) in enumerate(sample.iterrows()):
        imp = r["extra_info"]["impression_id"]
        sq = sonnet.get(f"{imp}_exploratory", "")
        oq = ours[i]
        recs.append((r, oq, sq))
        allq += [oq, sq]
    allq = list(dict.fromkeys(q for q in allq if q))
    qemb = {}
    for s in range(0, len(allq), 64):
        ch = allq[s:s + 64]
        for q, e in zip(ch, ec.embed([query_input(q) for q in ch])):
            qemb[q] = e.astype(np.float32)

    rows = []
    o_all, s_all = [], []
    for r, oq, sq in recs:
        g = r["reward_model"]["ground_truth"]
        g = json.loads(g) if isinstance(g, str) else g
        cand = [str(x) for x in g["candidate_items"]]
        tset = set(str(x) for x in g["target_items"])
        ids, emb = cache.get(cand)
        t = tset & set(ids)
        if not ids or not t:
            continue
        def sc(q):
            if not q or q not in qemb:
                return 0.0, []
            s = emb @ qemb[q]
            ranked = [ids[j] for j in np.argsort(-s, kind="mergesort")]
            return ndcg(ranked, t, 10), ranked
        on, _ = sc(oq); sn, _ = sc(sq)
        o_all.append(on); s_all.append(sn)
        rows.append((sn - on, on, sn, oq, sq, [title(x) for x in t], len(ids)))

    print(f"\nOURS mean NDCG@10: {np.mean(o_all):.4f}   SONNET: {np.mean(s_all):.4f}   n={len(o_all)}")

    rows.sort(reverse=True)  # biggest Sonnet advantage first
    lines = ["# Exploratory: Sonnet vs Ours (v3) — side by side", "",
             f"- {len(o_all)} exploratory test rows, dense NDCG@10",
             f"- OURS mean {np.mean(o_all):.4f} | SONNET mean {np.mean(s_all):.4f}", "",
             "## Largest Sonnet-over-ours gaps (where Sonnet wins big)", ""]
    for gap, on, sn, oq, sq, tgt, pool in rows[:8]:
        lines.append(f"### gap +{gap:.3f}  (ours {on:.3f} → sonnet {sn:.3f}, pool {pool})")
        lines.append(f"**true target(s):** {'; '.join(tgt)}")
        lines.append(f"**OURS:** {oq[:300]}")
        lines.append(f"**SONNET:** {sq[:300]}")
        lines.append("")
    lines.append("## Where OURS wins (for balance)")
    lines.append("")
    for gap, on, sn, oq, sq, tgt, pool in rows[-4:]:
        lines.append(f"### gap {gap:.3f}  (ours {on:.3f}, sonnet {sn:.3f})")
        lines.append(f"**true target(s):** {'; '.join(tgt)}")
        lines.append(f"**OURS:** {oq[:250]}")
        lines.append(f"**SONNET:** {sq[:250]}")
        lines.append("")
    Path("reports/exploratory_sonnet_vs_ours.md").write_text("\n".join(lines))
    print("wrote reports/exploratory_sonnet_vs_ours.md")


if __name__ == "__main__":
    main()
