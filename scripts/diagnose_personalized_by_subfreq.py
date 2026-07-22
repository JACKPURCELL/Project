"""v6 Personalized NDCG@10 stratified by how many times the target category appears in
the user's history (>=1 / >=3 / >=5). Tests whether tightening the 'stable interest'
definition (>=5) raises the score. Uses v6 generation; no retraining.
"""
import json, re, math
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
from sft_common import parse_history, ppath, load_config

CKPT = "checkpoints/mind_candidate_aware_intent_next1_v6_aucreward_400step/global_step_400/actor/merged_hf"


def pq(t, mx=220):
    s = (t or "").find("<answer>")
    if s < 0:
        m = re.search(r'\{"query"\s*:\s*"(.*?)"', t or "", re.S); v = m.group(1) if m else ""
    else:
        s += 8; e = t.find("</answer>", s); b = t[s:] if e < 0 else t[s:e]
        try: v = json.loads(b.strip()).get("query", "")
        except:
            m = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S); v = m.group(1) if m else ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v or "")
    return " ".join(w[:mx])


def ndcg(ranked, t, k=10):
    if not t: return 0.0
    dcg = sum(1/math.log2(r+1) for r, n in enumerate(ranked[:k], 1) if n in t)
    idcg = sum(1/math.log2(r+1) for r in range(1, min(len(t), k)+1))
    return dcg/idcg if idcg else 0.0


def main():
    cfg = load_config()
    news = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"])).set_index("news_id")
    cat = news['subcategory'].to_dict()
    beh = pd.read_parquet(ppath(cfg["paths"]["behaviors_parquet"])).set_index("impression_id")
    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob("data/processed/mind_candidate_aware_intent_next1_session_v5/test-*.parquet"))], ignore_index=True)
    df = df[df["extra_info"].map(lambda v: v["intent"] == "personalized")]
    rng = np.random.default_rng(42)
    sample = df.loc[rng.choice(df.index.to_numpy(), size=512, replace=False)].reset_index(drop=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(CKPT)
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, r in sample.iterrows()]
    llm = LLM(model=CKPT, dtype="bfloat16", gpu_memory_utilization=0.45, max_model_len=13312, enforce_eager=True, tensor_parallel_size=1)
    gen = [pq(o.outputs[0].text) for o in llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))]
    del llm

    cache = NewsEmbeddingCache(); ec = EmbeddingClient()
    qe = {}
    valid = [(i, q) for i, q in enumerate(gen) if q]
    for s in range(0, len(valid), 64):
        ch = valid[s:s+64]
        for (i, _), e in zip(ch, ec.embed([query_input(q) for _, q in ch])): qe[i] = np.asarray(e, np.float32)

    rows = []  # (freq, ndcg)
    for i, (_, r) in enumerate(sample.iterrows()):
        g = json.loads(r["reward_model"]["ground_truth"])
        imp = g["impression_id"]
        if imp not in beh.index: continue
        raw = beh.loc[imp]; raw = raw.iloc[0] if isinstance(raw, pd.DataFrame) else raw
        hist = [h for h in parse_history(raw["history"]) if h]
        tc = cat.get(str(g["target_items"][0]), "")
        freq = Counter(cat.get(h, "") for h in hist).get(tc, 0)
        ids, emb = cache.get([str(x) for x in g["candidate_items"]])
        tset = set(str(x) for x in g["target_items"]) & set(ids)
        if not ids or not tset: continue
        nd = 0.0
        if i in qe:
            sc = emb @ qe[i]; ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
            nd = ndcg(ranked, tset, 10)
        rows.append((freq, nd))

    rows = np.array(rows)
    out = ["# v6 Personalized NDCG@10 by target-SUBcategory history frequency", "",
           f"- {len(rows)} scored impressions", "",
           "| 目标subcategory历史出现次数 | 样本占比 | NDCG@10 |", "|---|---|---|"]
    for lo, hi, name in [(0, 999, "全部"), (0, 0, "==0 (新subcat,不在历史)"),
                         (1, 999, ">=1 (在历史)"), (2, 999, ">=2"), (3, 999, ">=3"),
                         (5, 999, ">=5"), (1, 2, "只1-2次")]:
        mask = (rows[:, 0] >= lo) & (rows[:, 0] <= hi)
        if mask.sum():
            out.append(f"| {name} | {mask.mean()*100:.0f}% | {rows[mask, 1].mean():.4f} |")
    Path("reports/personalized_by_subfreq.md").write_text("\n".join(out))
    print("\n".join(out)); print("wrote reports/personalized_by_subfreq.md")


if __name__ == "__main__":
    main()
