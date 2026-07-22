"""Does the 'adjacent, not core' window (category in history rank 3..8, i.e. NOT top-3
but within top-8) restore learnable signal to Exploratory?

Recomputes candidate Exploratory targets under several window definitions directly
from raw behaviors+news_meta, restricted to the same natural-val users, and measures
the target's history-similarity percentile (the metric from the label diagnostic:
0.5 = no signal, >0.5 = target more history-like than random candidate).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, default_news_meta


def parse_impr(s: str):
    out = []
    for tok in str(s).split():
        if "-" in tok:
            nid, lab = tok.rsplit("-", 1)
            out.append((nid, int(lab)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-glob", default="data/processed/mind_candidate_aware_intent_next1/val-*.parquet")
    ap.add_argument("--max-impr", type=int, default=1500, help="cap impressions scanned for speed")
    ap.add_argument("--out", default="reports/mind_exploratory_window_diag.md")
    args = ap.parse_args()

    # val user set (to stay on held-out users)
    vdf = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.val_glob))], ignore_index=True)
    val_users = set()
    for rm in vdf["reward_model"]:
        gt = rm["ground_truth"] if isinstance(rm, dict) else rm
        g = json.loads(gt) if isinstance(gt, str) else gt
        val_users.add(g["user_id"])
    print(f"val users: {len(val_users)}")

    behaviors = pd.read_parquet("data/processed/behaviors.parquet")
    news_meta = default_news_meta()
    cat_of = dict(zip(news_meta["news_id"].astype(str), news_meta["category"].astype(str)))

    beh = behaviors[behaviors["user_id"].isin(val_users)]
    print(f"val-user impressions: {len(beh)}")

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()

    # windows: (name, lo_rank_exclusive, hi_rank_inclusive) on history category ranking
    # current def = NOT in top-5  -> everything ranked >5 (or unseen category)
    windows = {
        "current(>top5)": ("gt", 5),
        "adj(top3..8)": ("band", 3, 8),
        "adj(top3..10)": ("band", 3, 10),
        "adj(top2..6)": ("band", 2, 6),
    }
    pct = {k: [] for k in windows}
    tneg = {k: [] for k in windows}
    counts = {k: 0 for k in windows}

    scanned = 0
    for row in beh.itertuples(index=False):
        if scanned >= args.max_impr:
            break
        hist = [h for h in str(row.history).split() if h]
        if not hist:
            continue
        hist_cats = [cat_of.get(str(nid)) for nid in hist]
        hist_cats = [c for c in hist_cats if c]
        if not hist_cats:
            continue
        ranked_cats = [c for c, _ in Counter(hist_cats).most_common()]
        rank_of = {c: i + 1 for i, c in enumerate(ranked_cats)}  # 1-based

        impr = parse_impr(row.impressions)
        clicked = [nid for nid, lab in impr if lab == 1]
        cand = [nid for nid, _ in impr]
        if not clicked or len(cand) < 3:
            continue
        ids, emb = cache.get([str(x) for x in cand])
        if not ids:
            continue
        idset = set(ids)
        # history centroid
        h_ids, h_emb = cache.get([str(x) for x in hist])
        if not h_ids:
            continue
        centroid = h_emb.mean(axis=0)
        centroid = centroid / max(1e-9, np.linalg.norm(centroid))
        sims = emb @ centroid
        scanned += 1

        for wname, spec in windows.items():
            tg = []
            for c in clicked:
                c = str(c)
                if c not in idset:
                    continue
                cat = cat_of.get(c)
                if cat is None:
                    continue
                r = rank_of.get(cat, 999)  # unseen category -> very low rank
                if spec[0] == "gt":
                    ok = r > spec[1]
                else:
                    ok = spec[1] < r <= spec[2]
                if ok:
                    tg.append(c)
            if not tg:
                continue
            tset = set(tg)
            neg_idx = [i for i, nid in enumerate(ids) if nid not in tset]
            if not neg_idx:
                continue
            counts[wname] += 1
            for c in tg:
                i = ids.index(c)
                pct[wname].append(float((sims < sims[i]).mean()))
                tneg[wname].append(float(sims[i] - sims[neg_idx].mean()))

    lines = []
    def w(s=""):
        lines.append(s)

    w("# Exploratory window redefinition — learnability check")
    w()
    w(f"- Scanned {scanned} val-user impressions with history")
    w("- `target percentile` = fraction of candidates the Exploratory target beats on")
    w("  history-similarity. 0.5 = no signal; >0.5 = target more history-like than a random candidate.")
    w("- Goal: a window that lifts percentile above the current ~0.48 while staying 'exploratory'")
    w("  (i.e. not collapsing into Personalized's top-3).")
    w()
    w("| window | rows w/ target | mean target percentile | mean (target-neg) history-sim |")
    w("|---|---|---|---|")
    for wname in windows:
        if pct[wname]:
            w(f"| {wname} | {counts[wname]} | {np.mean(pct[wname]):.3f} | {np.mean(tneg[wname]):+.4f} |")
    w()
    w("## Reading")
    w()
    w("- `current(>top5)` should reproduce the ~0.48 near-random percentile from the label diagnostic.")
    w("- A good replacement window has percentile clearly > 0.5 (learnable history signal) with a")
    w("  healthy row count. `adj(top3..8)` = 'categories the user knows but doesn't favor most'.")
    w()

    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
