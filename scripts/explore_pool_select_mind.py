"""Should the query name candidates from the impression pool instead of describing content?

The proposal: read the long-term history, pick the likely items out of the impression pool, and put
those items' words into the query ("the user probably wants this one"). The pool is genuinely in the
prompt in the candidate-aware v7 setting, so this is not leakage — it is a legal move the policy could
already make.

Three things need separating, and only the third is empirical:

  * legality  -- fine, the candidates are in the input by construction.
  * framing   -- if the query is a candidate's title, the frozen retriever degenerates into a lookup
                 and "generative retrieval" becomes "LLM reranker". That is a paper decision, not a
                 measurement, and it does not transfer to the full-catalog settings (ESCI/Amazon)
                 where no pool exists in the prompt.
  * does it work -- measured here.

Selection has to come from a rule that does not see the answer. Two honest ones, plus the oracle as a
ceiling:

    cand-self-K   top-K candidates ranked by the generated query itself  ("commit to your own read")
    cand-hist-K   top-K candidates ranked by the history vector          (the literal proposal)
    cand-oracle-1 the target's own title                                 (ceiling; leaks by design)

Needs two passes: rank candidates with the gen/aux vectors, then build and embed the augmented text.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from explore_concat_mind import head_words, keywords  # noqa: E402
from explore_fusion_mind import AUX_BLOCKS, INTENTS, block  # noqa: E402

from fusion_lab import ndcg_multi, ndcg_single, ranks_of, unit  # noqa: E402
from mind_qwen_embedding import (EmbeddingClient, NewsEmbeddingCache, default_news_meta,  # noqa: E402
                                 query_input)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="reports/fusion/mind_queries_trained.jsonl")
    ap.add_argument("--per-intent", type=int, default=512)
    ap.add_argument("--aux-words", type=int, default=150)
    ap.add_argument("--drop-intent", default="trending")
    ap.add_argument("--out", default="reports/fusion/POOLSELECT_mind.md")
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(
        "data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet"))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    rng = np.random.default_rng(42)
    picks = []
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        picks.append(sub.loc[rng.choice(sub.index.to_numpy(),
                                        size=min(args.per_intent, len(sub)), replace=False)])
    sample = pd.concat(picks, ignore_index=True)
    gen = [json.loads(l)["q"] for l in Path(args.cache).read_text().splitlines() if l.strip()]
    assert len(gen) == len(sample), (len(gen), len(sample))

    title_of = dict(zip(default_news_meta()["news_id"], default_news_meta()["title"]))
    keep = [i for i in range(len(sample)) if sample.iloc[i]["_intent"] != args.drop_intent]
    aux = {}
    for i in keep:
        u = next(m["content"] for m in sample.iloc[i]["prompt"] if m["role"] == "user")
        aux[i] = head_words(" ".join(x for x in (block(u, n)
                                                 for n in AUX_BLOCKS[sample.iloc[i]["_intent"]]) if x),
                            args.aux_words)

    client, cache_emb = EmbeddingClient(), NewsEmbeddingCache()

    def embed(texts):
        uniq = sorted({t for t in texts if t})
        out = {}
        for s in range(0, len(uniq), 64):
            ch = uniq[s:s + 64]
            for t, e in zip(ch, client.embed([query_input(t) for t in ch])):
                out[t] = unit(np.asarray(e, dtype=np.float32))
        return out

    print("pass 1: embedding generations + history blocks...", flush=True)
    v_gen = embed([gen[i] for i in keep])
    v_aux = embed([aux[i] for i in keep])

    # pass 1b: rank the impression pool with each vector, no labels involved
    KS = [1, 3]
    rows, picked = {}, {}
    for i in keep:
        r = sample.iloc[i]
        g = r["reward_model"]["ground_truth"]
        g = json.loads(g) if isinstance(g, str) else g
        ids, emb = cache_emb.get([str(x) for x in g["candidate_items"]])
        if not ids:
            continue
        emb = unit(np.asarray(emb, dtype=np.float32))
        tset = {str(x) for x in g["target_items"]} & set(ids)
        pos = np.asarray([j for j, n in enumerate(ids) if n in tset], dtype=np.int64)
        gv, xv = v_gen.get(gen[i]), v_aux.get(aux[i])
        if pos.size == 0 or xv is None:
            continue
        rows[i] = (ids, emb, pos)
        sg = emb @ gv if gv is not None else np.zeros(len(ids), np.float32)
        sx = emb @ xv
        titles = lambda order, k: " ".join(str(title_of.get(ids[j], "")) for j in order[:k])
        picked[i] = {}
        for k in KS:
            picked[i][f"cand-self-{k}"] = titles(np.argsort(-sg), k)
            picked[i][f"cand-hist-{k}"] = titles(np.argsort(-sx), k)
        picked[i]["cand-oracle-1"] = str(title_of.get(ids[pos[0]], ""))

    live = sorted(rows)
    print(f"pass 2: {len(live)} rows, building augmented queries...", flush=True)
    variants: dict[str, dict[int, str]] = {
        "gen only": {i: gen[i] for i in live},
        "kw-15": {i: (gen[i] + " " + keywords(aux[i], 15, set())).strip() for i in live},
    }
    for name in [f"cand-{s}-{k}" for k in KS for s in ("self", "hist")] + ["cand-oracle-1"]:
        variants[f"gen + {name}"] = {i: (gen[i] + " " + picked[i][name]).strip() for i in live}
        variants[f"{name} alone"] = {i: picked[i][name] for i in live}

    vec = embed([t for d in variants.values() for t in d.values()])

    recs = []
    for i in live:
        ids, emb, pos = rows[i]
        def score(v):
            if v is None:
                return 0.0
            rk = ranks_of(emb @ v, pos)
            return (ndcg_multi(rk, int(pos.size), 10) if pos.size > 1
                    else ndcg_single(int(rk[0]), 10))
        rec = {"intent": sample.iloc[i]["_intent"]}
        for n, texts in variants.items():
            rec[n] = score(vec.get(texts[i]))
        recs.append(rec)

    d = pd.DataFrame(recs)
    clean = [it for it in INTENTS if it != args.drop_intent]
    base = float(np.mean([d[d.intent == it]["gen only"].mean() for it in clean]))
    L = [f"# MIND: naming candidates from the impression pool instead of describing content", "",
         f"- {len(d)} rows, `{args.drop_intent}` excluded. Trained checkpoint, cached generations.",
         "- Candidates are selected by a rule that never sees the label: `self` ranks the pool with the",
         "  generated query, `hist` ranks it with the long-term-history vector. `oracle` is the target's",
         "  own title and is a **ceiling, not a method** — it is what perfect selection would score.", "",
         "| variant | " + " | ".join(clean) + " | MACRO | vs gen only |", "|---" * (len(clean) + 3) + "|"]
    for n in variants:
        per = [d[d.intent == it][n].mean() for it in clean]
        m = float(np.mean(per))
        L.append(f"| {n} | " + " | ".join(f"{x:.4f}" for x in per) + f" | {m:.4f} | {m - base:+.4f} |")
    Path(args.out).write_text("\n".join(L) + "\n")
    d.to_parquet(args.out.replace(".md", ".parquet"))
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
