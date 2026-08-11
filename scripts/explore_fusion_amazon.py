"""Amazon Beauty: fuse the generated description with the intent's own free context signal.

Same lever as the MIND and ESCI scripts. Beauty's weak spot is different from MIND's: nothing here is
negative, but Trending sits at `0.015` — the lowest absolute intent — and Personalized only moves
`0.025 -> 0.032`. Both have an obvious unused signal in their own prompt:

    personalized   -> PURCHASE HISTORY        (the durable interest being continued)
    complementary  -> RECENT PURCHASES        (the lead-in the follow-on must complement)
    trending       -> TRENDING CONTEXT        (the hot product types)
    brand_loyalty  -> PURCHASE HISTORY        (where the trusted brands appear)

Prompts are untouched; this changes only the scoring. Zero-shot by default.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from amazon_qwen_embedding import EmbeddingClient, ProductEmbeddingCache, query_input
from fusion_lab import holdout_gain, render, sweep_fusion, unit

INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]
BLOCKS = ["[PURCHASE HISTORY]", "[RECENT PURCHASES]", "[TRENDING CONTEXT]",
          "[RETRIEVAL DESCRIPTION REQUIREMENTS]", "[OUTPUT]"]
AUX_BLOCKS = {
    "personalized": ["[PURCHASE HISTORY]"],
    "complementary": ["[RECENT PURCHASES]"],
    "trending": ["[TRENDING CONTEXT]"],
    "brand_loyalty": ["[PURCHASE HISTORY]"],
}


def block(user_text: str, name: str) -> str:
    i = user_text.find(name)
    if i < 0:
        return ""
    i += len(name)
    ends = [user_text.find(b, i) for b in BLOCKS if user_text.find(b, i) > 0]
    return user_text[i:min(ends)].strip() if ends else user_text[i:].strip()


def parse_query(text, mx: int = 220) -> str:
    raw = text or ""
    s = raw.find("<answer>")
    if s < 0:
        m = re.search(r'\{"query"\s*:\s*"(.*?)"', raw, re.S)
        v = m.group(1) if m else ""
    else:
        s += len("<answer>")
        e = raw.find("</answer>", s)
        b = raw[s:] if e < 0 else raw[s:e]
        try:
            v = json.loads(b.strip()).get("query", "")
        except Exception:  # noqa: BLE001
            m = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S)
            v = m.group(1) if m else ""
    if not isinstance(v, str):
        return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(w[:mx]) if len(w) > mx else v.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--test-glob", default="data/processed/amazon_multi_intent/test-*.parquet")
    ap.add_argument("--per-intent", type=int, default=512)
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    ap.add_argument("--aux", choices=["intent", "ctx"], default="intent")
    ap.add_argument("--aux-words", type=int, default=150,
                    help="embedding server hard-caps at 512 TOKENS; titles are token-dense "
                         "(~1.7 tok/word), so 300 words overflowed at 526 tokens")
    ap.add_argument("--cache", default="reports/fusion/amazon_queries.jsonl")
    ap.add_argument("--label", default="Amazon zero-shot")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(args.test_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    rng = np.random.default_rng(42)  # identical draw to eval_amazon_multi_intent_testset.py
    picks = []
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        picks.append(sub.loc[rng.choice(sub.index.to_numpy(),
                                        size=min(args.per_intent, len(sub)), replace=False)])
    sample = pd.concat(picks, ignore_index=True)
    print(f"sampled {len(sample)}: {Counter(sample['_intent'])}", flush=True)

    cache = Path(args.cache)
    if cache.exists():
        gen = [json.loads(l)["q"] for l in cache.read_text().splitlines() if l.strip()]
        if len(gen) != len(sample):
            raise SystemExit(f"cache has {len(gen)} rows, sample has {len(sample)}; delete {cache}")
        print(f"loaded {len(gen)} cached queries", flush=True)
    else:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(args.checkpoint)
        prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                           add_generation_prompt=True)
                   for _, r in sample.iterrows()]
        llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
                  max_model_len=4608, enforce_eager=True, tensor_parallel_size=1)
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
        del llm
        gen = [parse_query(o.outputs[0].text) for o in outs]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("\n".join(json.dumps({"q": q}) for q in gen) + "\n")
        print(f"wrote {cache}", flush=True)

    def trim(t: str) -> str:
        w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", t)
        return " ".join(w[:args.aux_words])

    aux = []
    for _, r in sample.iterrows():
        u = next(m["content"] for m in r["prompt"] if m["role"] == "user")
        names = (AUX_BLOCKS[r["_intent"]] if args.aux == "intent"
                 else ["[PURCHASE HISTORY]", "[RECENT PURCHASES]"])
        aux.append(trim(" ".join(x for x in (block(u, n) for n in names) if x)))

    catalog = ProductEmbeddingCache()
    client = EmbeddingClient()
    emb = catalog.embeddings  # unit-norm on disk (verified)

    def embed_all(texts):
        uniq = sorted({t for t in texts if t})
        vec = {}
        for s in range(0, len(uniq), 32):
            ch = uniq[s:s + 32]
            for t, e in zip(ch, client.embed([query_input(t) for t in ch])):
                vec[t] = unit(np.asarray(e, dtype=np.float32))
        return vec

    print(f"embedding {len(set(gen))} queries + {len(set(aux))} aux contexts...", flush=True)
    v_gen, v_aux = embed_all(gen), embed_all(aux)

    per_intent, hold = {}, {}
    for it in INTENTS:
        rows = []
        for i, (_, r) in enumerate(sample.iterrows()):
            if r["_intent"] != it:
                continue
            g = json.loads(r["reward_model"]["ground_truth"])
            ti = catalog.target_index(str(g["target_item"]))
            if ti is None:
                continue
            gv, xv = v_gen.get(gen[i]), v_aux.get(aux[i])
            if xv is None:
                continue
            rows.append(dict(sim_gen=emb @ gv if gv is not None else np.zeros(len(emb), np.float32),
                             sim_aux=emb @ xv, pos=np.asarray([ti], dtype=np.int64)))
        per_intent[it] = sweep_fusion(rows)
        hold[it] = holdout_gain(rows)
        print(f"  {it} (n={len(rows)}): best "
              f"{max(per_intent[it], key=lambda k: per_intent[it][k])}", flush=True)

    note = (f"`alpha=1.0` is the generated description alone; `alpha=0.0` is the `--aux {args.aux}` "
            "context alone (no generation). Both endpoints are controls.")
    lines = [f"# Amazon Beauty retrieval fusion — {args.label}", "",
             f"- Checkpoint: `{args.checkpoint}` (zero-shot unless stated)",
             f"- {args.per_intent}/intent balanced sample (seed 42), full {len(emb):,}-product catalog, NDCG@10",
             f"- Auxiliary signal: `--aux {args.aux}`",
             f"- Auxiliary text trimmed to {args.aux_words} words (embedding server caps at 512 tokens)",
             "- Generation prompts unchanged; fusion happens after generation, at scoring time.", ""]
    lines += render("NDCG@10 by fusion variant", per_intent, note)
    lines += ["### Held-out variant selection", "",
              "The `best` column above is chosen on the same rows it is measured on, which overstates",
              "the gain. Here the variant is chosen on one half and scored on the other (2-fold, then",
              "averaged). `gen only` and `aux only` need no tuning, so they are unaffected and act as",
              "the reference points.", "",
              "| intent | gen only (a=1) | aux only (a=0) | held-out fusion | vs gen | picked |",
              "|---|---|---|---|---|---|"]
    for it, h in hold.items():
        g0, x0 = per_intent[it]["alpha=1.0"], per_intent[it]["alpha=0.0"]
        lines.append(f"| {it} | {g0:.4f} | {x0:.4f} | **{h['holdout']:.4f}** | "
                     f"{h['holdout'] - g0:+.4f} | {'/'.join(h['picked'])} |")
    mg = float(np.mean([per_intent[i]["alpha=1.0"] for i in hold]))
    mh = float(np.mean([hold[i]["holdout"] for i in hold]))
    lines.append(f"| **MACRO** | {mg:.4f} | "
                 f"{float(np.mean([per_intent[i]['alpha=0.0'] for i in hold])):.4f} | "
                 f"**{mh:.4f}** | {mh - mg:+.4f} | |")
    lines.append("")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
