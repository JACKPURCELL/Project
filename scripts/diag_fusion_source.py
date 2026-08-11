"""Where does MIND's post-training fusion gain actually come from?

The retraining decision hinges on one question. Fusion still buys `+0.0097` on MIND *after* training,
and there are two very different explanations:

  (a) **Rescue.** The gain sits on rows where the generated query was bad or unparseable, and the
      history vector simply covers for it. Then baking the skip connection into training buys little:
      training could fix those rows directly, and there is no structural complementarity to exploit.

  (b) **Complementarity.** The gain is spread across rows, including ones where generation already did
      well. Then the two vectors genuinely carry different information, and training the policy with
      the identity path present would free it to specialise on the residual — the ResNet argument.

Three measurements separate them, all from cached queries (no GPU, no training):

  1. bucket rows by generation-alone NDCG and see where the gain lands;
  2. win/loss/tie counts — a few big rescues look very different from a broad small shift;
  3. cos(v_gen, v_aux) — if the generated query is mostly restating the history, the skip connection
     frees nothing, whatever the bucket table says.

Also reports a per-row oracle alpha, which upper-bounds what any fixed or gated alpha could reach.

Trending is excluded: its auxiliary block contains the target headline verbatim in 79% of rows
(reports/fusion/leakage_mind.md), so it would dominate any "aux rescues generation" conclusion.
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
from explore_fusion_mind import AUX_BLOCKS, INTENTS, block, parse_query  # noqa: E402

from fusion_lab import ndcg_multi, ndcg_single, ranks_of, unit  # noqa: E402
from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="reports/fusion/mind_queries_trained.jsonl")
    ap.add_argument("--per-intent", type=int, default=512)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--aux-words", type=int, default=150)
    ap.add_argument("--drop-intent", default="trending", help="contaminated aux; see leakage report")
    ap.add_argument("--only-intent", default="", help="restrict to a single intent")
    ap.add_argument("--out", default="reports/fusion/DIAG_source.md")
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

    trim = lambda t: " ".join(re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", t)[:args.aux_words])
    aux = []
    for _, r in sample.iterrows():
        u = next(m["content"] for m in r["prompt"] if m["role"] == "user")
        aux.append(trim(" ".join(x for x in (block(u, n) for n in AUX_BLOCKS[r["_intent"]]) if x)))

    cache, client = NewsEmbeddingCache(), EmbeddingClient()

    def embed_all(texts):
        uniq = sorted({t for t in texts if t})
        v = {}
        for s in range(0, len(uniq), 32):
            ch = uniq[s:s + 32]
            for t, e in zip(ch, client.embed([query_input(t) for t in ch])):
                v[t] = unit(np.asarray(e, dtype=np.float32))
        return v

    print("embedding...", flush=True)
    v_gen, v_aux = embed_all(gen), embed_all(aux)

    ALPHAS = np.round(np.arange(0, 1.01, 0.1), 1)
    recs = []
    for i, (_, r) in enumerate(sample.iterrows()):
        it = r["_intent"]
        if it == args.drop_intent or (args.only_intent and it != args.only_intent):
            continue
        g = r["reward_model"]["ground_truth"]
        g = json.loads(g) if isinstance(g, str) else g
        ids, emb = cache.get([str(x) for x in g["candidate_items"]])
        if not ids:
            continue
        emb = unit(np.asarray(emb, dtype=np.float32))
        tset = {str(x) for x in g["target_items"]} & set(ids)
        pos = np.asarray([j for j, n in enumerate(ids) if n in tset], dtype=np.int64)
        xv = v_aux.get(aux[i])
        if pos.size == 0 or xv is None:
            continue
        gv = v_gen.get(gen[i])
        sg = emb @ gv if gv is not None else np.zeros(len(ids), np.float32)
        sx = emb @ xv
        score = (lambda s: (ndcg_multi(ranks_of(s, pos), int(pos.size), 10) if pos.size > 1
                            else ndcg_single(int(ranks_of(s, pos)[0]), 10)))
        curve = [score(a * sg + (1 - a) * sx) for a in ALPHAS]
        recs.append(dict(intent=it, parsed=gv is not None,
                         gen=curve[-1], aux=curve[0], fuse=score(args.alpha * sg + (1 - args.alpha) * sx),
                         oracle=max(curve), best_a=float(ALPHAS[int(np.argmax(curve))]),
                         cos=float(gv @ xv) if gv is not None else float("nan")))

    d = pd.DataFrame(recs)
    L = [f"# Where MIND's fusion gain comes from (trained policy, alpha={args.alpha})", "",
         f"- {len(d)} rows, intent `{args.drop_intent}` excluded (aux contains the target verbatim in 79% of rows)",
         f"- gen = generation alone; aux = history/session alone; fuse = blend at alpha={args.alpha}", "",
         "## 1. Where the gain lands, bucketed by how well generation alone did", "",
         "| bucket | n | gen | aux | fuse | Δ (fuse−gen) | share of total gain |", "|---|---|---|---|---|---|---|"]
    total = float((d["fuse"] - d["gen"]).sum())
    buckets = [("gen failed to parse", d[~d["parsed"]]),
               ("gen = 0 (miss)", d[d["parsed"] & (d["gen"] <= 0)]),
               ("gen 0–0.3", d[(d["gen"] > 0) & (d["gen"] <= 0.3)]),
               ("gen 0.3–0.7", d[(d["gen"] > 0.3) & (d["gen"] <= 0.7)]),
               ("gen > 0.7", d[d["gen"] > 0.7])]
    for name, b in buckets:
        if not len(b):
            continue
        dl = float((b["fuse"] - b["gen"]).sum())
        L.append(f"| {name} | {len(b)} | {b['gen'].mean():.4f} | {b['aux'].mean():.4f} | "
                 f"{b['fuse'].mean():.4f} | {b['fuse'].mean() - b['gen'].mean():+.4f} | "
                 f"{100 * dl / total if total else 0:+.0f}% |")
    win = int((d["fuse"] > d["gen"] + 1e-9).sum())
    loss = int((d["fuse"] < d["gen"] - 1e-9).sum())
    L += ["", "## 2. Is it a few big rescues, or a broad shift?", "",
          f"- rows improved: **{win}** ({100*win/len(d):.1f}%)",
          f"- rows hurt: **{loss}** ({100*loss/len(d):.1f}%)",
          f"- rows unchanged: {len(d)-win-loss} ({100*(len(d)-win-loss)/len(d):.1f}%)",
          f"- mean gain among improved rows: {(d[d['fuse']>d['gen']]['fuse']-d[d['fuse']>d['gen']]['gen']).mean():+.4f}",
          f"- mean loss among hurt rows: {(d[d['fuse']<d['gen']]['fuse']-d[d['fuse']<d['gen']]['gen']).mean():+.4f}", ""]
    ok = d[d["parsed"]]
    L += ["## 3. Are the two signals redundant?", "",
          f"- cos(v_gen, v_aux): mean **{ok['cos'].mean():.3f}**, median {ok['cos'].median():.3f}, "
          f"p10 {ok['cos'].quantile(.1):.3f}, p90 {ok['cos'].quantile(.9):.3f}",
          "- 1.0 would mean the generated query is a restatement of the history (skip connection frees",
          "  nothing); near 0 would mean they are orthogonal sources.", ""]
    hi, lo = ok[ok["cos"] >= ok["cos"].median()], ok[ok["cos"] < ok["cos"].median()]
    L += [f"- gain on the **more redundant** half (cos high): {(hi['fuse']-hi['gen']).mean():+.4f}",
          f"- gain on the **less redundant** half (cos low): {(lo['fuse']-lo['gen']).mean():+.4f}", "",
          "## 4. Headroom: per-row oracle alpha", "",
          f"- fixed alpha={args.alpha}: **{d['fuse'].mean():.4f}**",
          f"- per-row oracle alpha: **{d['oracle'].mean():.4f}** (unreachable, but bounds any gating scheme)",
          f"- generation alone: {d['gen'].mean():.4f}", "",
          "| intent | gen | fuse | oracle | headroom above fixed alpha |", "|---|---|---|---|---|"]
    for it in [i for i in INTENTS if i != args.drop_intent]:
        b = d[d["intent"] == it]
        if len(b):
            L.append(f"| {it} | {b['gen'].mean():.4f} | {b['fuse'].mean():.4f} | "
                     f"{b['oracle'].mean():.4f} | {b['oracle'].mean()-b['fuse'].mean():+.4f} |")
    Path(args.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
