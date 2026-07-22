"""Personalized history-summary A/B on BASE Qwen3-4B (zero-shot, vLLM), candidate-pool NDCG@10.
Same 3 variants as the Sonnet version: A_current / B_catpct / C_detail.
"""
from __future__ import annotations

import argparse, json, math, re
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
from sft_common import parse_history, ppath, load_config

MARK_A = "[LONG-TERM CLICK HISTORY]"


def summary_block(hist_ids, cat, subcat, entity_of, detail):
    cats = [cat.get(h, "") for h in hist_ids if cat.get(h, "")]
    n = len(cats)
    if not n:
        return ""
    cc = Counter(cats)
    lines = ["[HISTORY SUMMARY]", "This reader's long-term category mix (share of past clicks):"]
    for c, cnt in cc.most_common(6):
        line = f"- {c}: {100*cnt/n:.0f}%"
        if detail:
            subs = Counter(subcat.get(h, "") for h in hist_ids if cat.get(h, "") == c and subcat.get(h, ""))
            ents = Counter(e for h in hist_ids if cat.get(h, "") == c for e in (entity_of.get(h, []) or []))
            extra = []
            st = ", ".join(s for s, _ in subs.most_common(3))
            et = ", ".join(e for e, _ in ents.most_common(4))
            if st:
                extra.append(f"subtypes: {st}")
            if et:
                extra.append(f"often: {et}")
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
    ap.add_argument("--checkpoint", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    ap.add_argument("--out", default="reports/mind_personalized_summary_ab_qwen.md")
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

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    render = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    items = []  # (idx, variant, rendered)
    for idx, r in sample.iterrows():
        imp = r["extra_info"]["impression_id"]
        raw = beh.loc[imp]; raw = raw.iloc[0] if isinstance(raw, pd.DataFrame) else raw
        hist = [h for h in parse_history(raw["history"]) if h]
        msgs = [dict(m) for m in r["prompt"]]
        sysm = next(m for m in msgs if m["role"] == "system")
        base_user = next(m["content"] for m in msgs if m["role"] == "user")
        for v in variants:
            nm = [dict(sysm), {"role": "user", "content": build_user(base_user, hist, v)}]
            items.append((idx, v, render(nm)))

    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=13312, enforce_eager=True, tensor_parallel_size=1)
    out = llm.generate([it[2] for it in items], SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    del llm
    results = {}
    for (idx, v, _), o in zip(items, out):
        results[(idx, v)] = parse_query(o.outputs[0].text)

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

    lines = ["# Personalized history-summary A/B — BASE Qwen3-4B zero-shot (candidate-pool NDCG@10)", "",
             f"- {len(sample)} rows. Our trained v6 Personalized = 0.377; Sonnet A/B: A 0.406 / B 0.4145 / C 0.411", "",
             "| variant | NDCG@10 |", "|---|---|"]
    for v in variants:
        lines.append(f"| {v} | {np.mean(scores[v]):.4f} |")
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
