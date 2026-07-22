"""Keep the ORIGINAL Exploratory definition (category NOT in history top-5) and ask:
what signal can predict these clicks, if not long-term history?

For each original-definition Exploratory target, measure its history-similarity
percentile against several reference signals:
  - long-term history centroid (the biased metric used before)
  - current session centroid (last 3 clicks)
  - trending context text
  - zeitgeist context text
  - candidate-pool centroid (what is being shown right now)

percentile > 0.5 for a signal => that signal carries predictive information about
which candidate the user explores. This tells us whether Exploratory is learnable
under its true definition given the right signal, vs genuinely near-random.

Personalized is included as a control.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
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


def pct_of_targets(sims, ids, tset):
    out = []
    for i, nid in enumerate(ids):
        if nid in tset:
            out.append(float((sims < sims[i]).mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-impr", type=int, default=1200)
    ap.add_argument("--out", default="reports/mind_exploratory_signal_source.md")
    args = ap.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"]))
    news_meta = default_news_meta()
    cat_of = dict(zip(news_meta["news_id"].astype(str), news_meta["category"].astype(str)))
    title_of = dict(zip(news_meta["news_id"].astype(str), news_meta["title"].astype(str)))
    abs_of = dict(zip(news_meta["news_id"].astype(str), news_meta["abstract"].astype(str)))

    # val users
    vdf = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(
        "data/processed/mind_candidate_aware_intent_next1/val-*.parquet"))], ignore_index=True)
    val_users = set()
    for rm in vdf["reward_model"]:
        gt = rm["ground_truth"] if isinstance(rm, dict) else rm
        g = json.loads(gt) if isinstance(gt, str) else gt
        val_users.add(g["user_id"])

    # trending / zeitgeist context (optional signals)
    tr = pd.read_parquet(ppath(paths["trending_context_parquet"]))
    tr = tr[~tr["is_empty"]]
    trend_by_hour = dict(zip(pd.to_datetime(tr["hour_bucket"]), tr["context_text"]))
    zg_path = "data/processed/zeitgeist_context_causal_hourly.parquet"
    zg = pd.read_parquet(ppath(zg_path))
    zg = zg[~zg["is_empty"]]
    zbucket = "hour_bucket" if "hour_bucket" in zg.columns else "day_bucket"
    zg_by = dict(zip(pd.to_datetime(zg[zbucket]), zg["context_text"]))

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()

    def doc_text(nid):
        t = title_of.get(nid, "")
        a = str(abs_of.get(nid, ""))[:300]
        return f"{t} {a}".strip()

    # signals -> list of target percentiles, for exploratory (orig def) and personalized
    signals = ["history", "session", "trending", "zeitgeist", "pool"]
    pct = {intent: {s: [] for s in signals} for intent in ["exploratory", "personalized"]}
    counts = {intent: 0 for intent in ["exploratory", "personalized"]}

    scanned = 0
    beh = behaviors[behaviors["user_id"].isin(val_users)]
    for row in beh.itertuples(index=False):
        if scanned >= args.max_impr:
            break
        hist = [h for h in parse_history(row.history)]
        hist_cats = [cat_of.get(str(nid)) for nid in hist]
        hist_cats = [c for c in hist_cats if c]
        if not hist_cats:
            continue
        ranked = [c for c, _ in Counter(hist_cats).most_common()]
        top5 = set(ranked[:5])
        top3 = set(ranked[:3])
        impr = parse_impressions(row.impressions)
        clicked = [str(nid) for nid, lab in impr if int(lab) == 1]
        cand = [str(nid) for nid, _ in impr]
        if len(cand) < 3 or not clicked:
            continue
        ids, emb = cache.get(cand)
        if not ids:
            continue
        idset = set(ids)

        # targets under original definitions
        expl_tg = {c for c in clicked if c in idset and cat_of.get(c) and cat_of.get(c) not in top5}
        pers_tg = {c for c in clicked if c in idset and cat_of.get(c) and cat_of.get(c) in top3}
        if not expl_tg and not pers_tg:
            continue
        scanned += 1

        # reference signal embeddings
        session_ids = [str(x) for x in hist[-3:]]
        lt_ids = [str(x) for x in hist[:-3]] or [str(x) for x in hist]
        refs = {}
        refs["history"] = centroid(client, [doc_text(n) for n in lt_ids if doc_text(n)])
        refs["session"] = centroid(client, [doc_text(n) for n in session_ids if doc_text(n)])
        t_ts = pd.Timestamp(row.time)
        tr_txt = trend_by_hour.get(t_ts.floor("h"), "")
        zg_txt = zg_by.get(t_ts.floor("h"), "")
        refs["trending"] = centroid(client, [tr_txt]) if tr_txt else None
        refs["zeitgeist"] = centroid(client, [zg_txt]) if zg_txt else None
        pool_c = emb.mean(axis=0)
        pool_c = pool_c / max(1e-9, np.linalg.norm(pool_c))
        refs["pool"] = pool_c

        for intent, tset in [("exploratory", expl_tg), ("personalized", pers_tg)]:
            if not tset:
                continue
            counts[intent] += 1
            for s in signals:
                if refs[s] is None:
                    continue
                sims = emb @ refs[s]
                pct[intent][s].extend(pct_of_targets(sims, ids, tset))

    lines = []
    def w(s=""):
        lines.append(s)

    w("# Exploratory signal-source diagnostic (ORIGINAL definition kept)")
    w()
    w(f"- Scanned {scanned} val-user impressions. Exploratory = category NOT in history top-5 (unchanged).")
    w("- Each cell = mean percentile of the Exploratory/Personalized target's similarity to that signal")
    w("  among all candidates. 0.5 = that signal gives no predictive edge; >0.5 = it does.")
    w()
    w("| signal | Exploratory percentile | Personalized percentile |")
    w("|---|---|---|")
    for s in signals:
        e = np.mean(pct["exploratory"][s]) if pct["exploratory"][s] else float("nan")
        p = np.mean(pct["personalized"][s]) if pct["personalized"][s] else float("nan")
        w(f"| {s} | {e:.3f} | {p:.3f} |")
    w()
    w(f"- Exploratory rows: {counts['exploratory']}, Personalized rows: {counts['personalized']}")
    w()
    w("## Reading")
    w()
    w("- If Exploratory's **session** or **pool** percentile is clearly > 0.5 while **history** ~ 0.5,")
    w("  then the original-definition Exploratory IS learnable — just not from long-term history.")
    w("  The fix is to lean the intent on session/context, not to redefine the label toward history.")
    w("- If every signal is ~0.5 for Exploratory, the click is genuinely near-random given available")
    w("  signals, and only a label change (or accepting a low ceiling) can help.")
    w()

    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
