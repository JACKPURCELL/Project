"""Validate the proposed Session-Exploration definition BEFORE retraining.

Definition: a clicked target qualifies as Session-Exploration if
  (a) its category is NOT in the user's long-term history top-5  (genuine exploration
      away from stable identity), AND
  (b) its category IS among the current-session categories (last 3 clicks)  OR it is
      semantically close to the session centroid (session-driven).

We test, on held-out val users:
  - volume (rows / targets)
  - overlap with Personalized targets (must be ~0 -> distinct intent)
  - session-similarity percentile of these targets (expect > 0.5 -> learnable from session)
  - history-similarity percentile (expect ~ 0.5 -> confirms NOT long-history-driven)
Two operationalizations of (b): category-match, and semantic-topk to session.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, default_news_meta
from sft_common import parse_history, parse_impressions, ppath, load_config


def centroid(client, texts):
    if not texts:
        return None
    emb = client.embed(texts)
    c = emb.mean(axis=0)
    n = np.linalg.norm(c)
    return c / n if n > 1e-9 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-impr", type=int, default=2000)
    ap.add_argument("--session-clicks", type=int, default=3)
    ap.add_argument("--out", default="reports/mind_session_exploration_diag.md")
    args = ap.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"]))
    news_meta = default_news_meta()
    cat_of = dict(zip(news_meta["news_id"].astype(str), news_meta["category"].astype(str)))
    title_of = dict(zip(news_meta["news_id"].astype(str), news_meta["title"].astype(str)))
    abs_of = dict(zip(news_meta["news_id"].astype(str), news_meta["abstract"].astype(str)))

    vdf = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(
        "data/processed/mind_candidate_aware_intent_next1/val-*.parquet"))], ignore_index=True)
    val_users = set()
    for rm in vdf["reward_model"]:
        gt = rm["ground_truth"] if isinstance(rm, dict) else rm
        g = json.loads(gt) if isinstance(gt, str) else gt
        val_users.add(g["user_id"])

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()

    def doc(nid):
        return f"{title_of.get(nid,'')} {str(abs_of.get(nid,''))[:300]}".strip()

    # accumulators
    stats = {
        "cat": {"rows": 0, "targets": 0, "sess_pct": [], "hist_pct": []},
        "sem": {"rows": 0, "targets": 0, "sess_pct": [], "hist_pct": []},
    }
    overlap_personalized = {"cat": 0, "sem": 0}
    orig_expl_rows = 0
    pers_rows = 0
    scanned = 0

    beh = behaviors[behaviors["user_id"].isin(val_users)]
    for row in beh.itertuples(index=False):
        if scanned >= args.max_impr:
            break
        hist_all = [str(h) for h in parse_history(row.history)]
        if len(hist_all) < args.session_clicks + 1:
            continue
        session_ids = hist_all[-args.session_clicks:]
        lt_ids = hist_all[:-args.session_clicks]
        lt_cats = [cat_of.get(n) for n in lt_ids]
        lt_cats = [c for c in lt_cats if c]
        if not lt_cats:
            continue
        ranked = [c for c, _ in Counter(lt_cats).most_common()]
        top5 = set(ranked[:5])
        top3 = set(ranked[:3])
        session_cats = {cat_of.get(n) for n in session_ids if cat_of.get(n)}

        impr = parse_impressions(row.impressions)
        clicked = [str(n) for n, lab in impr if int(lab) == 1]
        cand = [str(n) for n, _ in impr]
        if len(cand) < 3 or not clicked:
            continue
        ids, emb = cache.get(cand)
        if not ids:
            continue
        idset = set(ids)
        scanned += 1

        # personalized targets (control) & original exploratory
        pers_tg = {c for c in clicked if c in idset and cat_of.get(c) in top3}
        orig_expl_tg = {c for c in clicked if c in idset and cat_of.get(c) and cat_of.get(c) not in top5}
        if pers_tg:
            pers_rows += 1
        if orig_expl_tg:
            orig_expl_rows += 1

        # session centroid for semantic variant + percentile reference
        sess_c = centroid(client, [doc(n) for n in session_ids if doc(n)])
        hist_c = centroid(client, [doc(n) for n in lt_ids if doc(n)])
        if sess_c is None or hist_c is None:
            continue
        sess_sim = emb @ sess_c
        hist_sim = emb @ hist_c

        # variant A: category-match session-exploration
        cat_tg = {c for c in clicked if c in idset and cat_of.get(c)
                  and cat_of.get(c) not in top5 and cat_of.get(c) in session_cats}
        # variant B: semantic session-exploration = not top5 category, but among top-K
        # session-similar candidates (session-driven), K = ceil(pool*0.3)
        k = max(1, int(np.ceil(len(ids) * 0.3)))
        sess_order = np.argsort(-sess_sim)[:k]
        sess_topk = {ids[i] for i in sess_order}
        sem_tg = {c for c in clicked if c in idset and cat_of.get(c)
                  and cat_of.get(c) not in top5 and c in sess_topk}

        for name, tg in [("cat", cat_tg), ("sem", sem_tg)]:
            if not tg:
                continue
            stats[name]["rows"] += 1
            stats[name]["targets"] += len(tg)
            overlap_personalized[name] += len(tg & pers_tg)
            for c in tg:
                i = ids.index(c)
                stats[name]["sess_pct"].append(float((sess_sim < sess_sim[i]).mean()))
                stats[name]["hist_pct"].append(float((hist_sim < hist_sim[i]).mean()))

    lines = []
    def w(s=""):
        lines.append(s)

    w("# Session-Exploration definition — pre-retrain validation")
    w()
    w(f"- Scanned {scanned} held-out val-user impressions (session = last {args.session_clicks} clicks,")
    w("  long-term = the rest). top-5 computed on long-term history only.")
    w(f"- Reference populations: original-def Exploratory rows = {orig_expl_rows}, Personalized rows = {pers_rows}")
    w()
    w("Definition (both need category NOT in long-term top-5 = genuine exploration):")
    w("- **cat** variant: target category IS one of the current-session click categories")
    w("- **sem** variant: target is among the top-30% session-similar candidates")
    w()
    w("| variant | rows | targets | overlap w/ Personalized | session percentile | history percentile |")
    w("|---|---|---|---|---|---|")
    for name in ["cat", "sem"]:
        s = stats[name]
        if s["targets"]:
            sp = np.mean(s["sess_pct"])
            hp = np.mean(s["hist_pct"])
            w(f"| {name} | {s['rows']} | {s['targets']} | {overlap_personalized[name]} | {sp:.3f} | {hp:.3f} |")
    w()
    w("## Reading")
    w()
    w("- Good outcome: session percentile clearly > 0.5 (learnable from session), history percentile")
    w("  near 0.5 (genuinely NOT a long-term interest -> real exploration, not Personalized), overlap")
    w("  with Personalized = 0 (disjoint by construction), and enough rows to train/eval.")
    w("- If session percentile is also ~0.5, session doesn't predict these clicks either and the intent")
    w("  stays unlearnable.")
    w("- Compare row count to the original Exploratory row count to see how much data the tighter")
    w("  definition retains.")
    w()

    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
