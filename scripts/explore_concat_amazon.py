"""Does appending purchase-history keywords to the generated query help on Amazon Beauty?

The MIND version of this study (scripts/explore_concat_mind.py) found +0.0254 macro NDCG@10 held
out, and that finding is what plan B implements. Whether it transfers here is untested, and there
is a specific reason to doubt it: the MIND gain came almost entirely from `personalized`, the one
intent with a very long history (median 1517 words), where ranking words by frequency actually
surfaces something. Amazon's histories are an order of magnitude shorter --

    MIND    personalized 1517   exploratory 124   trending 170   zeitgeist 125
    Amazon  personalized  156   complementary 55  brand_loyalty 115  trending 44

-- and MIND's own short-history intents only gained +0.013 to +0.015. So the prior is a small
effect. Measuring is cheap: generations are cached, only the augmented variants need embedding.

Two differences from the MIND script, both forced by the setting:
  * one target per row against the full 44k catalogue, not a ~39-item impression pool, so NDCG@10
    is zero on most rows however good the query is. Recall@100 and the median rank are reported
    alongside it, or a real improvement deep in the ranking would be invisible.
  * the same controls carry the argument: `head-K` (leading words, not keywords) separates "keywords
    matter" from "any extra text matters", and `shuf-K` (another user's history) separates
    information from length. On MIND those came out ~0 and negative respectively.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

from explore_fusion_amazon import AUX_BLOCKS, INTENTS, block  # noqa: E402

from amazon_qwen_embedding import EmbeddingClient, ProductEmbeddingCache, query_input  # noqa: E402
from fusion_lab import unit  # noqa: E402
from query_keywords import head_words, keywords  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="reports/fusion/amazon_queries_trained.jsonl")
    ap.add_argument("--per-intent", type=int, default=256)
    ap.add_argument("--ks", default="10,20,40")
    ap.add_argument("--out", default="reports/fusion/CONCAT_amazon.md")
    args = ap.parse_args()
    KS = [int(k) for k in args.ks.split(",")]

    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(
        "data/processed/amazon_multi_intent/test-*.parquet"))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])

    # The cached generations were produced by explore_fusion_amazon.py's draw: 512 per intent, seed
    # 42, intents drawn in order from ONE rng, so each intent's draw depends on the previous one.
    # That full draw has to be reproduced before anything can be subsetted, or query i lands on the
    # wrong row -- taking `gen_all[:96]` for a 24/intent run silently pairs 96 *personalized*
    # queries with rows from all four intents, and the resulting median rank (18,450 of 44k, near
    # random) looks like a finding rather than a misalignment.
    FULL = 512
    rng = np.random.default_rng(42)
    picks = []
    for it in INTENTS:
        sub = df[df._intent == it]
        picks.append(sub.loc[rng.choice(sub.index.to_numpy(),
                                        size=min(FULL, len(sub)), replace=False)])
    full = pd.concat(picks, ignore_index=True)
    gen_all = [json.loads(l)["q"] for l in Path(args.cache).read_text().splitlines() if l.strip()]
    if len(gen_all) != len(full):
        raise SystemExit(f"cache has {len(gen_all)} queries but the {FULL}/intent draw is "
                         f"{len(full)} rows -- they are not the same sample")

    keep = [i for it in INTENTS
            for i in [j for j in range(len(full)) if full.iloc[j]["_intent"] == it][:args.per_intent]]
    sample = full.iloc[keep].reset_index(drop=True)
    gen = [gen_all[i] for i in keep]

    # history text per row, plus one shuffled partner within the same intent for the control
    hist, partner = {}, {}
    for it in INTENTS:
        idx = [i for i in range(len(sample)) if sample.iloc[i]["_intent"] == it]
        for i in idx:
            u = next(m["content"] for m in sample.iloc[i]["prompt"] if m["role"] == "user")
            hist[i] = " ".join(x for x in (block(u, b) for b in AUX_BLOCKS[it]) if x)
        shuffled = list(idx); rng.shuffle(shuffled)
        partner.update(dict(zip(idx, shuffled)))

    variants: dict[str, dict[int, str]] = {"gen only": {i: gen[i] for i in range(len(sample))}}
    for k in KS:
        variants[f"kw-{k}"] = {i: (gen[i] + " " + keywords(hist[i], k)).strip()
                               for i in range(len(sample))}
        variants[f"head-{k}"] = {i: (gen[i] + " " + head_words(hist[i], k)).strip()
                                 for i in range(len(sample))}
        variants[f"shuf-{k}"] = {i: (gen[i] + " " + keywords(hist[partner[i]], k)).strip()
                                 for i in range(len(sample))}

    client, cache = EmbeddingClient(), ProductEmbeddingCache()
    emb = unit(np.asarray(cache.embeddings, dtype=np.float32))
    texts = sorted({t for d in variants.values() for t in d.values() if t})
    print(f"embedding {len(texts)} unique queries over a {emb.shape[0]:,}-item catalogue...")
    vec: dict[str, np.ndarray] = {}
    for s in range(0, len(texts), 32):
        chunk = texts[s:s + 32]
        for t, e in zip(chunk, client.embed([query_input(x) for x in chunk])):
            vec[t] = unit(np.asarray(e, dtype=np.float32))

    tgt = {}
    for i in range(len(sample)):
        g = sample.iloc[i]["reward_model"]["ground_truth"]
        g = json.loads(g) if isinstance(g, str) else g
        j = cache.target_index(str(g.get("target_item", "")))
        if j is not None:
            tgt[i] = j

    recs = []
    for i in tgt:
        rec = {"intent": sample.iloc[i]["_intent"]}
        for name, texts_i in variants.items():
            v = vec.get(texts_i[i])
            if v is None:
                rec[name] = np.nan; continue
            sc = emb @ v
            rank = 1 + int(np.count_nonzero(sc > sc[tgt[i]]))
            rec[name] = rank
        recs.append(rec)
    d = pd.DataFrame(recs)

    def ndcg10(r):  # single target, so NDCG@10 collapses to the discount or zero
        return np.where(r <= 10, 1.0 / np.log2(r + 1.0), 0.0)

    L = ["# Amazon Beauty: appending purchase-history keywords to the generated query", "",
         f"- {len(d)} rows, {args.per_intent}/intent, trained checkpoint, cached generations.",
         "- Full 44k-item catalogue, one target per row. NDCG@10 is zero on most rows whatever the",
         "  query, so recall@100 and the median rank carry the signal.",
         "- `head-K` = leading K words of the history (not keywords); `shuf-K` = another user's",
         "  keywords. On MIND these came out ~0 and negative, which is what rules out",
         "  'any extra text helps' and 'length helps'.", ""]
    for metric, fmt in (("NDCG@10", "{:.4f}"), ("recall@100", "{:.4f}"), ("median rank", "{:,.0f}")):
        L += [f"## {metric}", "",
              "| variant | " + " | ".join(INTENTS) + " | MACRO |", "|---" * (len(INTENTS) + 2) + "|"]
        base = None
        for name in variants:
            per = []
            for it in INTENTS:
                r = d[d.intent == it][name].to_numpy(dtype=float)
                r = r[~np.isnan(r)]
                per.append(ndcg10(r).mean() if metric == "NDCG@10"
                           else (r <= 100).mean() if metric == "recall@100" else np.median(r))
            m = float(np.mean(per))
            if base is None:
                base = m
            delta = "" if name == "gen only" else f"  ({m - base:+.4f})" if metric != "median rank" else ""
            L.append(f"| {name} | " + " | ".join(fmt.format(x) for x in per) + f" | {fmt.format(m)}{delta} |")
        L.append("")
    Path(args.out).write_text("\n".join(L) + "\n")
    d.to_parquet(args.out.replace(".md", ".parquet"))
    print("\n".join(L))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
