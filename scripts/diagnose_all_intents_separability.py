"""For all four intents, measure how DISTINGUISHABLE the labeled target is inside its
candidate pool — the property that caps NDCG. A target that is one of many
near-identical candidates cannot be ranked #1 no matter how good the query is.

Two separability probes per (intent, definition):
  1. category-distractors: how many pool candidates share the target's category
     (fewer = more separable). Personalized's ceiling problem showed up here.
  2. semantic-rank: rank the target by cosine to an ORACLE query = the target's own
     title+abstract. If even the oracle can't put the target near the top, the pool
     has near-duplicate candidates and the label is intrinsically low-ceiling.
     (This is the achievable-ceiling metric; >0.9 NDCG oracle = learnable to high value.)

We also test alternative, more-precise label definitions for the weak intents:
  - Personalized: category-top3 (current)  vs  subcategory-match  vs  history-entity-match
  - Exploratory (session): current session def  (sanity re-check separability)
  - Trending / Zeitgeist: current defs (re-check they really are separable)
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input, default_news_meta
from sft_common import parse_history, parse_impressions, ppath, load_config


def ndcg(ranked, targets, k=10):
    if not targets:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in targets)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(targets), k) + 1))
    return dcg / idcg if idcg else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-impr", type=int, default=1200)
    ap.add_argument("--session-clicks", type=int, default=3)
    ap.add_argument("--out", default="reports/mind_all_intents_separability.md")
    args = ap.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    beh = pd.read_parquet(ppath(paths["behaviors_parquet"]))
    nm = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    cat_of = dict(zip(nm["news_id"].astype(str), nm["category"].astype(str)))
    sub_of = dict(zip(nm["news_id"].astype(str), nm["subcategory"].astype(str)))
    title_of = dict(zip(nm["news_id"].astype(str), nm["title"].astype(str)))
    abs_of = dict(zip(nm["news_id"].astype(str), nm["abstract"].astype(str)))

    # existing targets artifact for trending/zeitgeist (already-built labels)
    tgt = pd.read_parquet(ppath("data/processed/targets_causal_zeitgeist.parquet"))
    trend_tg = {int(r.impression_id): set(map(str, r.trending_target)) for r in tgt.itertuples(index=False)}
    zeit_tg = {int(r.impression_id): set(map(str, r.zeitgeist_target)) for r in tgt.itertuples(index=False)}

    vdf = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(
        "data/processed/mind_candidate_aware_intent_next1/val-*.parquet"))], ignore_index=True)
    vu = set()
    for rm in vdf["reward_model"]:
        g = rm["ground_truth"]
        g = json.loads(g) if isinstance(g, str) else g
        vu.add(g["user_id"])

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()

    def doc(nid):
        return f"{title_of.get(nid,'')} {str(abs_of.get(nid,''))[:300]}".strip()

    # definitions to test: name -> function(clicked, cand, hist_ctx) -> set(target ids)
    def hist_top(hist, k, level="cat"):
        m = cat_of if level == "cat" else sub_of
        cats = [m.get(n) for n in hist]
        cats = [c for c in cats if c]
        return set(c for c, _ in Counter(cats).most_common(k))

    # accumulators: def_name -> {distractors:[], oracle_ndcg:[], rows:0}
    defs = ["pers_cat_top3", "pers_subcat_top3", "pers_entity", "explore_session",
            "trending", "zeitgeist"]
    acc = {d: {"distractors": [], "oracle": [], "rows": 0, "targets": 0} for d in defs}

    ent_of = dict(zip(nm["news_id"].astype(str), nm["entity_ids"]))

    def ents(nid):
        e = ent_of.get(nid, [])
        if hasattr(e, "tolist"):
            e = e.tolist()
        return set(str(x) for x in (e or []))

    scanned = 0
    for row in beh[beh["user_id"].isin(vu)].itertuples(index=False):
        if scanned >= args.max_impr:
            break
        imp = int(row.impression_id)
        hist_all = [str(h) for h in parse_history(row.history)]
        if len(hist_all) < args.session_clicks + 1:
            continue
        session_ids = hist_all[-args.session_clicks:]
        lt_ids = hist_all[:-args.session_clicks]
        lt_cats = [cat_of.get(n) for n in lt_ids]
        if not [c for c in lt_cats if c]:
            continue
        impr = parse_impressions(row.impressions)
        clicked = [str(n) for n, l in impr if int(l) == 1]
        cand = [str(n) for n, _ in impr]
        if len(cand) < 3 or not clicked:
            continue
        ids, emb = cache.get(cand)
        if not ids:
            continue
        idset = set(ids)
        scanned += 1

        top3_cat = hist_top(lt_ids, 3, "cat")
        top5_cat = hist_top(lt_ids, 5, "cat")
        top3_sub = hist_top(lt_ids, 3, "sub")
        hist_ents = set()
        for n in lt_ids:
            hist_ents |= ents(n)
        session_cats = {cat_of.get(n) for n in session_ids if cat_of.get(n)}

        candidate_targets = {
            "pers_cat_top3": [c for c in clicked if c in idset and cat_of.get(c) in top3_cat],
            "pers_subcat_top3": [c for c in clicked if c in idset and sub_of.get(c) in top3_sub],
            "pers_entity": [c for c in clicked if c in idset and cat_of.get(c) in top3_cat and (ents(c) & hist_ents)],
            "explore_session": [c for c in clicked if c in idset and cat_of.get(c) and cat_of.get(c) not in top5_cat and cat_of.get(c) in session_cats],
            "trending": [c for c in clicked if c in idset and c in trend_tg.get(imp, set())],
            "zeitgeist": [c for c in clicked if c in idset and c in zeit_tg.get(imp, set())],
        }

        # oracle query embeddings for targets present
        for dname, tg in candidate_targets.items():
            if not tg:
                continue
            acc[dname]["rows"] += 1
            acc[dname]["targets"] += len(tg)
            tset = set(tg)
            for t in tg:
                tcat = cat_of.get(t)
                same = sum(1 for c in ids if cat_of.get(c) == tcat)
                acc[dname]["distractors"].append(same)
            # oracle ndcg: query = target text(s), truncated to stay under the 512-tok embed cap
            qtext = " ".join(doc(t) for t in tg)[:800]
            qe = client.embed([query_input(qtext)])[0].astype(np.float32)
            scores = emb @ qe
            ranked = [ids[i] for i in np.argsort(-scores, kind="mergesort")]
            acc[dname]["oracle"].append(ndcg(ranked, tset, 10))

    lines = []
    def w(s=""):
        lines.append(s)
    w("# All-intent label separability & achievable ceiling")
    w()
    w(f"- {scanned} held-out val-user impressions.")
    w("- **category distractors** = mean # pool candidates sharing the target's category (lower = more separable).")
    w("- **oracle NDCG@10** = ceiling when the query IS the target's own text. If this is < ~0.7 the pool has")
    w("  near-duplicate candidates and the label is intrinsically low-ceiling no matter how good the policy is.")
    w()
    w("| definition | rows | targets | category distractors | ORACLE NDCG@10 (ceiling) |")
    w("|---|---|---|---|---|")
    for d in defs:
        a = acc[d]
        if not a["oracle"]:
            continue
        w(f"| {d} | {a['rows']} | {a['targets']} | {np.mean(a['distractors']):.1f} | **{np.mean(a['oracle']):.3f}** |")
    w()
    w("## Reading")
    w()
    w("- If a definition's ORACLE ceiling is high (>0.85) but training NDCG is ~0.3, the label is fine and the")
    w("  policy just isn't there yet — keep training / better prompt.")
    w("- If the ORACLE ceiling itself is low (~0.4-0.6), the label is intrinsically ambiguous (many near-duplicate")
    w("  candidates) — no policy can reach 0.45; the LABEL DEFINITION must change.")
    w("- For Personalized, compare cat_top3 vs subcat_top3 vs entity: the one with fewest distractors AND highest")
    w("  oracle ceiling is the better label.")
    w()
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
