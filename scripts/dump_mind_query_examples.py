"""Dump one good v7 query example per MIND intent (query + target + rank), for the report appendix."""
import json, re, math
from pathlib import Path
import numpy as np, pandas as pd
from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input
from sft_common import ppath, load_config

CKPT = "checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf"
INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]


def pq(t, mx=220):
    s = (t or "").find("<answer>")
    if s < 0:
        m = re.search(r'\{"query"\s*:\s*"(.*?)"', t or "", re.S); v = m.group(1) if m else ""
    else:
        s += 8; e = t.find("</answer>", s); b = t[s:] if e < 0 else t[s:e]
        try: v = json.loads(b.strip()).get("query", "")
        except:
            m = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S); v = m.group(1) if m else ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v or ""); return " ".join(w[:mx])


def main():
    cfg = load_config()
    news = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"])).set_index("news_id")
    def desc(nid):
        nid = str(nid); r = news.loc[nid] if nid in news.index else None
        return f"[{r['category']}/{r['subcategory']}] {str(r['title'])[:70]}" if r is not None else nid
    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob("data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet"))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    rng = np.random.default_rng(3)
    picks = pd.concat([df[df["_intent"] == it].loc[rng.choice(df[df["_intent"] == it].index.to_numpy(), size=80, replace=False)] for it in INTENTS]).reset_index(drop=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(CKPT)
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, r in picks.iterrows()]
    llm = LLM(model=CKPT, dtype="bfloat16", gpu_memory_utilization=0.4, max_model_len=13312, enforce_eager=True, tensor_parallel_size=1)
    gen = [pq(o.outputs[0].text) for o in llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))]
    del llm

    cache = NewsEmbeddingCache(); ec = EmbeddingClient()
    qe = {}
    valid = [(i, q) for i, q in enumerate(gen) if q]
    for s in range(0, len(valid), 64):
        ch = valid[s:s+64]
        for (i, _), e in zip(ch, ec.embed([query_input(q) for _, q in ch])): qe[i] = np.asarray(e, np.float32)

    best = {}  # intent -> (rank, query, target)
    for i, (_, r) in enumerate(picks.iterrows()):
        it = r["_intent"]; g = json.loads(r["reward_model"]["ground_truth"])
        ids, emb = cache.get([str(x) for x in g["candidate_items"]])
        tset = set(str(x) for x in g["target_items"]) & set(ids)
        if not ids or not tset or i not in qe: continue
        sc = emb @ qe[i]; ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
        tgt = list(tset)[0]; rank = ranked.index(tgt) + 1
        if it not in best or rank < best[it][0]:
            best[it] = (rank, gen[i], desc(tgt))
    out = ["## MIND v7 query examples (one good hit per intent)", ""]
    for it in INTENTS:
        if it in best:
            rk, q, tg = best[it]
            out.append(f"**[{it}]** target rank {rk}")
            out.append(f"- TARGET: {tg}")
            out.append(f"- QUERY: {q[:280]}")
            out.append("")
    Path("reports/mind_query_examples.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
