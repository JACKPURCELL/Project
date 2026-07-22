"""Look at v6 Personalized queries and WHY they miss the target.
For each impression: generate query, rank candidates, record target rank + what outranks it.
Dump worst misses and a few hits for contrast, with query text + target title + top distractors.
"""
import json, re, math
from pathlib import Path
import numpy as np, pandas as pd
from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
from sft_common import ppath, load_config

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


def main():
    cfg = load_config()
    news = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"])).set_index("news_id")
    def desc(nid):
        nid = str(nid)
        if nid in news.index:
            r = news.loc[nid]
            return f"[{r['category']}/{r['subcategory']}] {str(r['title'])[:65]}"
        return nid

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob("data/processed/mind_candidate_aware_intent_next1_session_v5/test-*.parquet"))], ignore_index=True)
    df = df[df["extra_info"].map(lambda v: v["intent"] == "personalized")]
    rng = np.random.default_rng(7)
    sample = df.loc[rng.choice(df.index.to_numpy(), size=200, replace=False)].reset_index(drop=True)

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

    recs = []
    for i, (_, r) in enumerate(sample.iterrows()):
        g = json.loads(r["reward_model"]["ground_truth"])
        ids, emb = cache.get([str(x) for x in g["candidate_items"]])
        tset = set(str(x) for x in g["target_items"]) & set(ids)
        if not ids or not tset or i not in qe: continue
        sc = emb @ qe[i]; order = np.argsort(-sc, kind="mergesort")
        ranked = [ids[j] for j in order]
        tgt = list(tset)[0]
        trank = ranked.index(tgt) + 1
        above = ranked[:min(trank-1, 5)]  # distractors ahead of target
        recs.append({"i": i, "q": gen[i], "tgt": tgt, "trank": trank, "pool": len(ids), "above": above, "ntgt": len(tset)})

    recs.sort(key=lambda x: -x["trank"])
    out = ["# v6 Personalized — why queries miss the target", "",
           f"- {len(recs)} scored impressions; mean target rank {np.mean([r['trank'] for r in recs]):.1f}, "
           f"median {np.median([r['trank'] for r in recs]):.0f}", "",
           "## Worst misses (target ranked far down)"]
    for r in recs[:10]:
        out.append(f"\n### target rank {r['trank']}/{r['pool']}")
        out.append(f"**TARGET:** {desc(r['tgt'])}")
        out.append(f"**QUERY:** {r['q'][:260]}")
        out.append(f"**ranked ABOVE target:** " + " | ".join(desc(a) for a in r['above']))
    out.append("\n## Good hits (for contrast)")
    for r in [x for x in recs if x['trank'] <= 2][:5]:
        out.append(f"\n### target rank {r['trank']}")
        out.append(f"**TARGET:** {desc(r['tgt'])}")
        out.append(f"**QUERY:** {r['q'][:260]}")
    Path("reports/personalized_miss_diag.md").write_text("\n".join(out))
    print("\n".join(out)); print("wrote reports/personalized_miss_diag.md")


if __name__ == "__main__":
    main()
