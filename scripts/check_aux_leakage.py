"""How often does the target's own title sit verbatim in the auxiliary context we fuse with?

The fusion experiments score candidates against a second vector built from a context block the prompt
already contains. That is only an interesting retrieval result if the block does not simply *contain
the answer*. For one intent it does:

    MIND trending      79.3% of rows have the target headline verbatim in [TRENDING CONTEXT]
    MIND personalized   3.3%
    MIND exploratory    0.7%
    MIND zeitgeist      0.0%
    Amazon personalized 1.3%   complementary 2.0%   trending 0.0%   brand_loyalty 0.7%

MIND Trending is defined as "the target is in the top-5% globally-clicked pool of the last hour", and
[TRENDING CONTEXT] *is* that pool, so the overlap is a tautology of the intent's construction rather
than a bug or a temporal leak — the block is genuinely available at inference. But it means the
`alpha=0.0` (context-only) column for Trending measures "the answer is written in the prompt", not
"context is a good query". Any Trending fusion gain must be read as an artifact, and the honest
conclusions come from the other intents, which are clean.

Run this whenever a new auxiliary block is introduced, before believing a gain it produces.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mind", "amazon"], required=True)
    ap.add_argument("--per-intent", type=int, default=150)
    ap.add_argument("--prefix-chars", type=int, default=60,
                    help="how much of the normalized title must appear; short titles match by chance")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.dataset == "mind":
        from explore_fusion_mind import AUX_BLOCKS, INTENTS, block
        meta = pd.read_parquet("data/processed/news_meta.parquet")
        title = dict(zip(meta["news_id"].astype(str), meta["title"].astype(str)))
        pattern = "data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet"
        targets_of = lambda r: [str(x) for x in (json.loads(r["reward_model"]["ground_truth"])
                                                 if isinstance(r["reward_model"]["ground_truth"], str)
                                                 else r["reward_model"]["ground_truth"])["target_items"]]
    else:
        from explore_fusion_amazon import AUX_BLOCKS, INTENTS, block
        meta = pd.read_parquet("data/processed/amazon_item_meta.parquet")
        title = dict(zip(meta["item_id"].astype(str), meta["title"].astype(str)))
        pattern = "data/processed/amazon_multi_intent/test-*.parquet"
        targets_of = lambda r: [str(json.loads(r["reward_model"]["ground_truth"])["target_item"])]

    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(pattern))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    rng = np.random.default_rng(42)
    picks = []
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        picks.append(sub.loc[rng.choice(sub.index.to_numpy(),
                                        size=min(args.per_intent, len(sub)), replace=False)])
    sample = pd.concat(picks, ignore_index=True)

    rows = []
    for it in INTENTS:
        n = d = 0
        for _, r in sample[sample["_intent"] == it].iterrows():
            u = next(m["content"] for m in r["prompt"] if m["role"] == "user")
            aux = norm(" ".join(x for x in (block(u, b) for b in AUX_BLOCKS[it]) if x))
            leaked = False
            for t in targets_of(r):
                key = norm(title.get(t, ""))[:args.prefix_chars].strip()
                if key and key in aux:
                    leaked = True
                    break
            n += int(leaked)
            d += 1
        rows.append((it, n, d))

    lines = [f"# Auxiliary-context leakage — {args.dataset}", "",
             f"Fraction of rows whose target title appears verbatim (first {args.prefix_chars} "
             f"normalized chars) inside the auxiliary block that intent fuses with.",
             f"Sample: {args.per_intent}/intent, seed 42.", "",
             "| intent | aux block(s) | leaked | n | rate |", "|---|---|---|---|---|"]
    for it, n, d in rows:
        blocks = "+".join(b.strip("[]").lower() for b in AUX_BLOCKS[it])
        flag = "  **<- artifact**" if n / d > 0.25 else ""
        lines.append(f"| {it} | {blocks} | {n} | {d} | {n / d:.3f}{flag} |")
    lines += ["", "A high rate does not mean the block is unavailable at inference — it means the",
              "context-only (`alpha=0.0`) column for that intent measures 'the answer is written in",
              "the prompt' rather than 'context makes a good query', so a fusion gain there is not a",
              "retrieval result.", ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        from pathlib import Path
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
