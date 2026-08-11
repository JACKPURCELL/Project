"""Can text-level concatenation replace retrieval-side fusion?

The fusion result says `score = a*cos(item, v_gen) + (1-a)*cos(item, v_aux)` buys MIND `+0.0097`.
The natural follow-up is: instead of keeping `a` at inference, train the policy to *write the history
keywords into the query itself*. Then there is one text, one vector, one retrieval — and the "two
signals" are added in the prompt rather than in the scorer.

That proposal rests on an assumption worth testing before spending a training run on it:

    embed(gen_text + " " + aux_keywords)  ~=  a*v_gen + (1-a)*v_aux ?

It is not obviously true. The encoder is non-linear and mean-pools over tokens, so appending K words
does not add a vector — it *re-reads the whole thing*, and the mixing weight is whatever the pooler
decides, roughly in proportion to token count and not under our control.

This script measures it directly, with no training and no generation (queries come from the cache):

  1. Build concat variants of the already-generated query: append K words of history, three ways.
       head-K   first K words of the aux block          (a dumb baseline)
       kw-K     top-K content keywords by frequency     (what "concat the key history keywords" means)
       new-K    top-K keywords NOT already in the query (the residual version: add only what's missing)
  2. Score each variant with the same NDCG@10 harness as the fusion sweep, against the same rows.
  3. Project v_concat onto span{v_gen, v_aux} by least squares. The coefficients say which vector
     mixture the concatenation actually landed on; the residual norm says how much of it is neither.

Trending is excluded by default: its aux block contains the target headline verbatim in 79% of rows,
so appending its keywords would be appending the answer.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from explore_fusion_mind import AUX_BLOCKS, INTENTS, block  # noqa: E402

from fusion_lab import ndcg_multi, ndcg_single, ranks_of, unit  # noqa: E402
from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input  # noqa: E402

# Small closed-class list. Keyword extraction here only has to be reasonable, not clever: the point
# is to test whether the *information* helps, so a stronger extractor would confound the result.
STOP = set("""a an the and or but if then than that this these those of in on at to for from with by
about into over after before between out against during without within along across behind beyond up
entities clicked excluding older session
down off above below is are was were be been being am do does did doing have has had having will
would shall should can could may might must it its it's he she they them his her their our your my
me we you i as so such no not nor only own same too very s t just don now here there when where why
how what which who whom all any both each few more most other some new news say says said one two get
gets got make makes made go goes going see sees seen take takes taken back after year years day days
time times week month first last long way well also like still even much many""".split())


def keywords(text: str, k: int, exclude: set[str]) -> str:
    """Top-k content words by frequency, ties broken by first appearance, surface form preserved."""
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", text)
    counts: Counter[str] = Counter()
    surface: dict[str, str] = {}
    order: dict[str, int] = {}
    for i, w in enumerate(words):
        lw = w.lower()
        if len(lw) < 3 or lw in STOP or lw.isdigit() or lw in exclude:
            continue
        counts[lw] += 1
        surface.setdefault(lw, w)
        order.setdefault(lw, i)
    ranked = sorted(counts, key=lambda w: (-counts[w], order[w]))[:k]
    return " ".join(surface[w] for w in sorted(ranked, key=lambda w: order[w]))


def head_words(text: str, k: int) -> str:
    return " ".join(re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", text)[:k])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="reports/fusion/mind_queries_trained.jsonl")
    ap.add_argument("--per-intent", type=int, default=512)
    ap.add_argument("--aux-words", type=int, default=150)
    ap.add_argument("--ks", default="20,40,80")
    ap.add_argument("--kw-from-full", action="store_true",
                    help="extract keywords from the untruncated history block, not the 150-word "
                         "window used for the auxiliary vector")
    ap.add_argument("--strategies", default="head,kw,new,shuf",
                    help="drop controls once they have been established, to save embedding calls")
    ap.add_argument("--drop-intent", default="trending")
    ap.add_argument("--label", default="trained")
    ap.add_argument("--out", default="reports/fusion/CONCAT_mind.md")
    args = ap.parse_args()
    KS = [int(x) for x in args.ks.split(",")]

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

    keep = [i for i, (_, r) in enumerate(sample.iterrows()) if r["_intent"] != args.drop_intent]
    # `aux` is the text that becomes the auxiliary *vector*, so it must respect the embedding
    # server's 512-token cap. Keyword extraction has no such constraint — only its K-word output
    # gets embedded — so it reads `kw_src`, the untruncated block. This matters: personalized's
    # history is a median 1492 words, of which 150 is 13%, and inside that window nothing repeats,
    # so frequency ranking silently degenerates into document order.
    aux, kw_src = {}, {}
    for i in keep:
        r = sample.iloc[i]
        u = next(m["content"] for m in r["prompt"] if m["role"] == "user")
        raw = " ".join(x for x in (block(u, n) for n in AUX_BLOCKS[r["_intent"]]) if x)
        aux[i] = head_words(raw, args.aux_words)
        kw_src[i] = raw if args.kw_from_full else aux[i]

    # `shuf-K` is the control that decides whether this is information or just more text: the same
    # number of keywords, extracted the same way, but from a DIFFERENT reader's history within the
    # same intent. If it scores like `kw-K`, the gain is a lexical-density artifact, not personalization.
    shuffled = {}
    perm_rng = np.random.default_rng(0)
    for it in INTENTS:
        rows = [i for i in keep if sample.iloc[i]["_intent"] == it]
        if not rows:
            continue
        perm = perm_rng.permutation(len(rows))
        perm[perm == np.arange(len(rows))] = (perm[perm == np.arange(len(rows))] + 1) % len(rows)
        for src, dst in zip(rows, [rows[p] for p in perm]):
            shuffled[src] = kw_src[dst]

    # variant name -> {row index: text}
    variants: dict[str, dict[int, str]] = {"gen only": {i: gen[i] for i in keep},
                                           "aux only": {i: aux[i] for i in keep}}
    want = set(args.strategies.split(","))
    for k in KS:
        if "head" in want:
            variants[f"head-{k}"] = {i: (gen[i] + " " + head_words(aux[i], k)).strip() for i in keep}
        if "kw" in want:
            variants[f"kw-{k}"] = {i: (gen[i] + " " + keywords(kw_src[i], k, set())).strip()
                                   for i in keep}
        if "new" in want:
            variants[f"new-{k}"] = {
                i: (gen[i] + " " + keywords(
                    kw_src[i], k, {w.lower() for w in re.findall(r"[A-Za-z0-9]+", gen[i])})).strip()
                for i in keep}
        if "shuf" in want:
            variants[f"shuf-{k}"] = {i: (gen[i] + " " + keywords(shuffled[i], k, set())).strip()
                                     for i in keep}

    client, cache_emb = EmbeddingClient(), NewsEmbeddingCache()
    uniq = sorted({t for d in variants.values() for t in d.values() if t})
    print(f"embedding {len(uniq)} unique texts across {len(variants)} variants...", flush=True)
    vec: dict[str, np.ndarray] = {}
    for s in range(0, len(uniq), 64):
        ch = uniq[s:s + 64]
        for t, e in zip(ch, client.embed([query_input(t) for t in ch])):
            vec[t] = unit(np.asarray(e, dtype=np.float32))
        if s % 1280 == 0:
            print(f"  {s}/{len(uniq)}", flush=True)

    ALPHAS = np.round(np.arange(0, 1.001, 0.05), 2)
    recs = []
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
        gv, xv = vec.get(gen[i]), vec.get(aux[i])
        if pos.size == 0 or xv is None:
            continue

        def score(s_vec: np.ndarray) -> float:
            rk = ranks_of(s_vec, pos)
            return (ndcg_multi(rk, int(pos.size), 10) if pos.size > 1
                    else ndcg_single(int(rk[0]), 10))

        sg = emb @ gv if gv is not None else np.zeros(len(ids), np.float32)
        sx = emb @ xv
        rec = {"intent": r["_intent"], "parsed": gv is not None}
        for name, texts in variants.items():
            v = vec.get(texts[i])
            rec[name] = score(emb @ v) if v is not None else score(np.zeros(len(ids), np.float32))
        curve = [score(a * sg + (1 - a) * sx) for a in ALPHAS]
        rec["fuse 0.5"] = float(curve[list(ALPHAS).index(0.50)])
        rec["oracle a"] = float(max(curve))
        for a, c in zip(ALPHAS, curve):
            rec[f"a={a:.2f}"] = float(c)
        # Where does each concat land in span{v_gen, v_aux}? Least squares on the 2-vector basis.
        if gv is not None:
            G = np.stack([gv, xv])            # 2 x d, both unit
            M = G @ G.T                       # 2 x 2 Gram
            for name, texts in variants.items():
                v = vec.get(texts[i])
                if v is None or name in ("gen only", "aux only"):
                    continue
                c = np.linalg.solve(M, G @ v)
                rec[f"_a[{name}]"] = float(c[0] / (c[0] + c[1])) if abs(c[0] + c[1]) > 1e-6 else np.nan
                rec[f"_res[{name}]"] = float(np.linalg.norm(v - c @ G))
        recs.append(rec)

    d = pd.DataFrame(recs)
    names = list(variants) + ["fuse 0.5", "oracle a"]
    clean = [it for it in INTENTS if it != args.drop_intent]

    L = [f"# MIND: text concatenation vs retrieval-side fusion ({args.label} checkpoint)", "",
         f"- {len(d)} rows, `{args.drop_intent}` excluded (its aux block contains the target verbatim "
         "in 79% of rows)",
         "- Queries are the cached generations; nothing was regenerated and no prompt was changed.",
         "- `head-K` appends the first K words of the history block; `kw-K` the top-K content keywords;",
         "  `new-K` only those keywords **not already present in the generated query**.",
         "- `fuse 0.5` is the vector-space blend at alpha=0.5; `oracle a` is the per-row best alpha "
         "(unreachable upper bound).", "",
         "## 1. NDCG@10 — does putting the history in the text do what alpha does in the scorer?", "",
         "| variant | " + " | ".join(clean) + " | MACRO | vs gen only |", "|---" * (len(clean) + 3) + "|"]
    base = float(np.mean([d[d.intent == it]["gen only"].mean() for it in clean]))
    for n in names:
        per = [d[d.intent == it][n].mean() for it in clean]
        m = float(np.mean(per))
        star = "**" if n in ("gen only", "fuse 0.5") else ""
        L.append(f"| {star}{n}{star} | " + " | ".join(f"{x:.4f}" for x in per)
                 + f" | {star}{m:.4f}{star} | {m - base:+.4f} |")

    L += ["", "## 2. Where does the concatenated text land in vector space?", "",
          "Least-squares projection of `v_concat` onto span{`v_gen`, `v_aux`}, per row, parsed rows only.",
          "`effective alpha` = weight on the generated query. `residual` is the part of `v_concat` that",
          "is in **neither** direction — if concatenation were vector addition it would be 0.", "",
          "| variant | effective alpha (median) | p10-p90 | residual norm (median) |", "|---|---|---|---|"]
    ok = d[d["parsed"]]
    for n in names:
        col = f"_a[{n}]"
        if col not in ok:
            continue
        a, res = ok[col].dropna(), ok[f"_res[{n}]"].dropna()
        L.append(f"| {n} | {a.median():.2f} | {a.quantile(.1):.2f} – {a.quantile(.9):.2f} | "
                 f"{res.median():.3f} |")

    L += ["", "### 2b. Matched comparison: concat vs the vector blend *at concat's own effective alpha*", "",
          "If concatenation were just a milder blend, it would score whatever the alpha curve scores at",
          "its effective alpha. Anything above that line is the non-linear part doing real work.", "",
          "| alpha | vector blend MACRO |", "|---|---|"]
    for a in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00):
        col = f"a={a:.2f}"
        if col in d:
            L.append(f"| {a:.2f} | {float(np.mean([d[d.intent==it][col].mean() for it in clean])):.4f} |")

    L += ["", "## 3. Per-row: is a *different* K per row / per intent the missing piece?", "",
          "| intent | best fixed variant | its NDCG | per-row oracle over all variants | gap |",
          "|---|---|---|---|---|"]
    vnames = list(variants)
    for it in clean:
        b = d[d.intent == it]
        best = max(vnames, key=lambda n: b[n].mean())
        orc = b[vnames].max(axis=1).mean()
        L.append(f"| {it} | {best} | {b[best].mean():.4f} | {orc:.4f} | {orc - b[best].mean():+.4f} |")
    b = d
    best = max(vnames, key=lambda n: float(np.mean([d[d.intent == it][n].mean() for it in clean])))
    L.append(f"| **MACRO** | {best} | "
             f"{float(np.mean([d[d.intent==it][best].mean() for it in clean])):.4f} | "
             f"{float(np.mean([d[d.intent==it][vnames].max(axis=1).mean() for it in clean])):.4f} | |")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(L) + "\n")
    d.to_parquet(args.out.replace(".md", ".parquet"))
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
