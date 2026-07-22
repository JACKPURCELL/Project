"""Is the Exploratory label learnable?

For each Exploratory row we have: the user's history (rendered in the prompt), the
current candidate pool, and the clicked target(s). The policy can only predict the
target from history+session+context. So the question is: are Exploratory targets
distinguishable from the other candidates using the signal the model actually has?

We measure, per row, in the frozen embedding space:
  - cos(target, history_centroid)         — how related is the click to past interests
  - cos(mean non-target candidate, history_centroid)
  - the percentile rank of the target's history-similarity among all candidates
If the target's history-similarity percentile is ~0.5 (no better than a coin flip),
the label carries no history signal and is near-unlearnable from history.

We also compare against Personalized as a positive control (should show high signal).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, default_news_meta

INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]


def parse_history_titles(user_content: str) -> list[str]:
    """Pull the '- [cat/subcat] Title - abstract' lines out of the history+session blocks."""
    lines = []
    in_block = False
    for line in user_content.splitlines():
        if line.startswith("[LONG-TERM CLICK HISTORY]") or line.startswith("[CURRENT SESSION]"):
            in_block = True
            continue
        if line.startswith("[") and line.endswith("]"):
            in_block = False
        if in_block and line.strip().startswith("- ["):
            # strip the leading "- [cat/subcat] "
            m = re.match(r"- \[[^\]]*\]\s*(.*)", line.strip())
            if m:
                lines.append(m.group(1)[:200])
    return lines


def cos(a, b):
    return float(np.dot(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-glob", default="data/processed/mind_candidate_aware_intent_next1/val-*.parquet")
    ap.add_argument("--per-intent", type=int, default=256)
    ap.add_argument("--out", default="reports/mind_exploratory_label_diag.md")
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.val_glob))], ignore_index=True)

    def io(rm):
        gt = rm["ground_truth"] if isinstance(rm, dict) else rm
        g = json.loads(gt) if isinstance(gt, str) else gt
        return g["intent"]

    df["_intent"] = df["reward_model"].map(io)
    rng = np.random.default_rng(42)
    picks = []
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        n = min(args.per_intent, len(sub))
        picks.append(df.loc[rng.choice(sub.index.to_numpy(), size=n, replace=False)])
    sample = pd.concat(picks, ignore_index=True)

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()

    # per-intent accumulators
    tgt_hist = defaultdict(list)       # cos(target, history centroid)
    neg_hist = defaultdict(list)       # cos(mean negative, history centroid)
    tgt_pct = defaultdict(list)        # percentile of target's history-sim among candidates (1=most similar)
    no_hist = defaultdict(int)

    for _, r in sample.iterrows():
        it = r["_intent"]
        g = r["reward_model"]["ground_truth"]
        g = json.loads(g) if isinstance(g, str) else g
        cand = [str(x) for x in g["candidate_items"]]
        targets = set(str(x) for x in g["target_items"])
        ids, emb = cache.get(cand)
        tset = targets & set(ids)
        if not ids or not tset:
            continue
        # history titles from prompt
        user_msg = next(m["content"] for m in r["prompt"] if m["role"] == "user")
        hist = parse_history_titles(user_msg)
        if not hist:
            no_hist[it] += 1
            continue
        hist_emb = client.embed(hist)  # already normalized
        centroid = hist_emb.mean(axis=0)
        centroid = centroid / max(1e-9, np.linalg.norm(centroid))
        sims = emb @ centroid  # cos of each candidate to history centroid
        tgt_idx = [i for i, nid in enumerate(ids) if nid in tset]
        neg_idx = [i for i, nid in enumerate(ids) if nid not in tset]
        if not neg_idx:
            continue
        for ti in tgt_idx:
            tgt_hist[it].append(float(sims[ti]))
            # percentile: fraction of candidates with LOWER history-sim than this target
            tgt_pct[it].append(float((sims < sims[ti]).mean()))
        neg_hist[it].append(float(sims[neg_idx].mean()))

    lines = []
    def w(s=""):
        lines.append(s)

    w("# Exploratory label learnability diagnostic")
    w()
    w(f"- {len(sample)} rows ({args.per_intent}/intent, natural val)")
    w("- History centroid = mean embedding of history+session titles. Signal = is the clicked target")
    w("  closer to (or farther from) the user's history than the other candidates?")
    w("- `target percentile` = fraction of candidates the target beats on history-similarity.")
    w("  0.5 = target is a random pick w.r.t. history (no signal). >0.5 = target more history-like; <0.5 = less.")
    w()
    w("| intent | cos(target,hist) | cos(neg,hist) | target-neg | target percentile | no-history rows |")
    w("|---|---|---|---|---|---|")
    for it in INTENTS:
        if not tgt_hist[it]:
            continue
        th = np.mean(tgt_hist[it])
        nh = np.mean(neg_hist[it])
        pct = np.mean(tgt_pct[it])
        w(f"| {it} | {th:.4f} | {nh:.4f} | {th-nh:+.4f} | {pct:.3f} | {no_hist[it]} |")
    w()
    w("## Reading")
    w()
    w("- **Personalized** is the positive control: targets should be markedly closer to history")
    w("  (target-neg > 0, percentile > 0.5).")
    w("- **Exploratory**: if percentile ≈ 0.5 and target-neg ≈ 0, the clicked article is, in embedding")
    w("  terms, indistinguishable from a random candidate given the history — the label carries no")
    w("  learnable history signal and the ceiling is near chance. If percentile is well below 0.5, the")
    w("  label is anti-correlated with history (by construction: category NOT in top-5), meaning the")
    w("  model must predict *away* from history, which is a much weaker and noisier signal.")
    w()

    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
