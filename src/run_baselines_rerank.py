"""Baselines under TWO evaluation protocols (decided 2026-06-16).

Protocol A — RERANK (MIND standard; primary, comparable to Rec-R1/GLoSS):
    target = the CURRENT impression's clicked news (per source);
    pool   = the CURRENT impression's own candidate list (~24 items).

Protocol B — RETRIEVAL (our multi-intent evidence; keeps future-5 + @1/3/5):
    target = the user's NEXT up-to-future_k clicks (per source);
    pool   = UNION of the candidate lists of the future impressions those clicks came from
             (a controlled pool, median ~60 — not full-corpus, so no exposure-bias collapse;
             targets are guaranteed in-pool because they came from these impressions).

Retriever/doc view:
    Queries are internal retrieval strings, not user-facing search sentences. News docs are rendered
    as metadata-enriched text (category + subcategory + title + abstract + entity labels). B2 keeps
    Rec-R1's native BM25 long-query form; other baselines use the frozen BGE side unless explicitly
    ablated elsewhere.
Fairness is controlled by the SAME final top-K and the SAME ground-truth, not by the retriever.

Under each protocol we score:
    B1 flat-profile single query (BGE) · B2 Rec-R1-style long query (BM25) ·
    B3 prompt-engineered per-intent templates (BGE) · B4 CEILING (BGE; query reverse-built from
    the TRUE target categories) at two granularities: category (~div=high) / subcategory (~div=low).

Run: python src/run_baselines_rerank.py [--n 5000]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    SOURCES,
    TEMPLATES,
    bm25_scores,
    build_future_pools,
    build_future_targets,
    build_news_doc_texts,
    cat_phrase,
    category_counter,
    join_phrases,
    load_config,
    load_entity_labels,
    load_news_lookups,
    parse_history,
    ppath,
    simple_tokenize,
    top_categories,
)

B3_TMPL = {
    "personalized": "personalized long term interest {c} news updates analysis",
    "exploratory": "exploratory novel category outside usual {c} topics news",
    "trending": "trending popular high click volume news current topics",
    "zeitgeist": "zeitgeist breaking current event burst news today",
}


def subcat_phrase(sub: str) -> str:
    return sub.replace("_", " ").replace("-", " ") if sub else ""


def b4_query(source, tg_ids, cat_of, sub_of, granularity, top_n=2):
    """CEILING query reverse-built from the source's ACTUAL target categories."""
    if granularity == "sub":
        subs = [s for s, _ in category_counter(tg_ids, sub_of).most_common(top_n) if s]
        phrases = [subcat_phrase(s) for s in subs] or \
                  [cat_phrase(c) for c, _ in category_counter(tg_ids, cat_of).most_common(top_n)]
    else:
        phrases = [cat_phrase(c) for c, _ in category_counter(tg_ids, cat_of).most_common(top_n)]
    return TEMPLATES[source][0].format(topic=join_phrases(phrases))


def ndcg_at(hits, k, n_rel):
    dcg = sum(1 / math.log2(i + 2) for i, h in enumerate(hits[:k]) if h)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, n_rel)))
    return dcg / ideal if ideal > 0 else 0.0


class BGE:
    def __init__(self, name, prefix, bs=64):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.t = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.m = AutoModel.from_pretrained(name).to(self.dev).eval()
        self.prefix, self.bs = prefix, bs

    def enc(self, texts, q=True):
        texts = [(self.prefix + (t or "")) if q else (t or "") for t in texts]
        out = []
        with self.t.no_grad():
            for i in range(0, len(texts), self.bs):
                e = self.tok(texts[i:i + self.bs], padding=True, truncation=True,
                             max_length=256, return_tensors="pt").to(self.dev)
                out.append(self.m(**e).last_hidden_state[:, 0].cpu().numpy().astype(np.float32))
        x = np.concatenate(out) if out else np.zeros((0, 768), np.float32)
        return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    args = ap.parse_args()
    cfg = load_config()
    rf = cfg["recall_filter"]
    ks = cfg["allocation"]["eval_ks"]
    future_k = int(cfg["target"]["future_k"])

    targets = pd.read_parquet(ppath(cfg["paths"]["targets_parquet"]))
    beh = pd.read_parquet(ppath(cfg["paths"]["behaviors_parquet"]))
    nm = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"])).copy()
    lk = load_news_lookups(nm)
    cat_of, sub_of, title_of = lk["cat_of"], lk["sub_of"], lk["title_of"]
    ids = nm.news_id.tolist()
    id2row = {n: i for i, n in enumerate(ids)}
    hist_of = dict(zip(beh.drop_duplicates("user_id").user_id,
                       beh.drop_duplicates("user_id").history.map(parse_history)))
    pool_of = dict(zip(beh.impression_id,
                       beh.impressions.map(lambda s: [t[:t.rfind("-")] for t in str(s).split()] if s else [])))
    abstract_of = lk["abstract_of"]
    news_docs = build_news_doc_texts(nm, cfg, load_entity_labels(cfg))

    # BM25 token lookup (for B2 = Rec-R1, its native retriever).
    doc_toks = {n: simple_tokenize(news_docs[i]) for i, n in enumerate(ids)}

    print("rolling future targets (with per-target origin screen)...")
    fut = build_future_targets(targets, future_k)

    enc = BGE(rf["retriever_model"], rf["bge_query_prefix"], int(rf["encode_batch_size"]))
    cache_dir = ppath(cfg["paths"]["processed_dir"]) / "cache"
    emb_path = cache_dir / cfg.get("retrieval", {}).get("bge_doc_cache", "bge_news_meta_emb.npy")
    if emb_path.exists() and np.load(emb_path, mmap_mode="r").shape[0] == len(ids):
        emb = np.load(emb_path)
    else:
        emb = enc.enc(news_docs, q=False)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, emb)
    sub = targets.sample(n=min(args.n, len(targets)), random_state=42)

    def hist_titles(uid, cap=15):
        return ". ".join(title_of.get(n, "") for n in hist_of.get(uid, [])[-cap:] if title_of.get(n))

    def recr1_long_query(uid, cap=15):
        """Rec-R1 native form: ONE information-rich query — history titles+abstracts concatenated
        (from PROFILE, NOT from targets). BM25 thrives on this lexical density."""
        parts = []
        for n in hist_of.get(uid, [])[-cap:]:
            parts.append(title_of.get(n, "")); parts.append(abstract_of.get(n, ""))
        return simple_tokenize(" ".join(parts)) or ["news"]

    # cache a BGE-scored ranking of a pool for a given query embedding
    def topk_bge(qe, pool, K):
        prow = [id2row[p] for p in pool]
        sims = emb[prow] @ qe
        order = np.argsort(-sims)[:K]
        return set(pool[j] for j in order)

    def rank_bge(qe, pool):  # full ranking (for RRF / ndcg)
        prow = [id2row[p] for p in pool]
        order = np.argsort(-(emb[prow] @ qe))
        return [pool[j] for j in order]

    def rank_bm25(qtok, pool):
        scores = bm25_scores(qtok, [doc_toks[p] for p in pool],
                             k1=float(cfg.get("retrieval", {}).get("bm25_k1", 1.5)),
                             b=float(cfg.get("retrieval", {}).get("bm25_b", 0.75)))
        order = np.argsort(-np.asarray(scores, dtype=np.float32))
        return [pool[j] for j in order]

    # ---------- Metrics per the formal definitions (Decision 2.6) ----------
    # per-source = micro (each target judged in ITS OWN screen pool, union over the intent's
    # queries); aggregate = single query (B1/B2) or union over intents (ours), micro per target.
    hdr = "  ".join(f"R@{k}" for k in ks)

    def run_protocol(which):
        # per-source micro accumulators + aggregate accumulator
        per = {m: {s: {k: [] for k in ks} for s in SOURCES} for m in ["B3", "B4cat", "B4sub"]}
        aggm = {b: {k: [] for k in ks} for b in ["B1", "B2", "ours_B4sub"]}
        # collect queries to batch-encode (BGE methods)
        flat, fidx, items, b2_jobs = [], [], [], []
        for r in sub.itertuples(index=False):
            if which == "A":
                # single screen: target = current impression clicks, pool = current pool
                cur_pool = [p for p in pool_of.get(r.impression_id, []) if p in id2row]
                if not cur_pool:
                    continue
                src_tg = {s: [t for t in getattr(r, f"{s}_target") if t in set(cur_pool)] for s in SOURCES}
                # pool for every target = the current screen
                pool_for = {t: cur_pool for s in SOURCES for t in src_tg[s]}
                cur_pools = {r.impression_id: cur_pool}
            else:
                fr = fut.get(r.impression_id, {})
                origin = fr.get("_origin", {})
                src_tg = {s: [t for t in fr.get(s, []) if t in id2row and t in origin] for s in SOURCES}
                # pool for each target = its ORIGIN screen's pool (micro, no merged pool)
                pool_for = {}
                cur_pools = {}
                for s in SOURCES:
                    for t in src_tg[s]:
                        imp = origin[t]
                        pl = cur_pools.get(imp)
                        if pl is None:
                            pl = [p for p in pool_of.get(imp, []) if p in id2row]
                            cur_pools[imp] = pl
                        pool_for[t] = pl
                cur_pool = None
            agg_tg = [t for s in SOURCES for t in src_tg[s]]
            agg_tg = list(dict.fromkeys(agg_tg))  # dedupe, keep order
            if not agg_tg:
                continue
            ri = len(items)
            items.append({"src_tg": src_tg, "pool_for": pool_for, "agg_tg": agg_tg,
                          "cur_pool": cur_pool, "user": r.user_id})
            # B1 flat (BGE), aggregate
            flat.append(hist_titles(r.user_id) or "news"); fidx.append(("B1agg", ri, None))
            # B2 Rec-R1 (BM25), aggregate
            b2_jobs.append((ri, recr1_long_query(r.user_id)))
            top = top_categories(hist_of.get(r.user_id, []), cat_of, 1)
            c = cat_phrase(top[0]) if top else "general"
            for s in SOURCES:
                if not src_tg[s]:
                    continue
                flat.append(B3_TMPL[s].format(c=c)); fidx.append(("B3", ri, s))
                flat.append(b4_query(s, src_tg[s], cat_of, sub_of, "cat")); fidx.append(("B4cat", ri, s))
                flat.append(b4_query(s, src_tg[s], cat_of, sub_of, "sub")); fidx.append(("B4sub", ri, s))
        E = enc.enc(flat, True)

        # per-source micro (B3/B4cat/B4sub): each is a single query per intent
        for k_idx, (m, ri, s) in enumerate(fidx):
            if m in ("B3", "B4cat", "B4sub"):
                it = items[ri]
                tgts = it["src_tg"][s]
                for K in ks:
                    hits = sum(1 for t in tgts if t in topk_bge(E[k_idx], it["pool_for"][t], K))
                    per[m][s][K].append(hits / len(tgts))
                # collect B4sub queries for the "ours" aggregate (union over all intents)
                if m == "B4sub":
                    it.setdefault("oursq", []).append(E[k_idx])
        # aggregate B1 (single query vs full next-K, micro)
        for k_idx, (m, ri, s) in enumerate(fidx):
            if m == "B1agg":
                it = items[ri]
                for K in ks:
                    hits = sum(1 for t in it["agg_tg"] if t in topk_bge(E[k_idx], it["pool_for"][t], K))
                    aggm["B1"][K].append(hits / len(it["agg_tg"]))
        # aggregate B2 (BM25 single query vs full next-K, micro)
        for ri, qtok in b2_jobs:
            it = items[ri]
            # rank each needed pool once with BM25
            ranked = {}
            for K in ks:
                hit = 0
                for t in it["agg_tg"]:
                    pl = it["pool_for"][t]
                    key = id(pl)
                    rr = ranked.get(key)
                    if rr is None:
                        rr = rank_bm25(qtok, pl); ranked[key] = rr
                    if t in set(rr[:K]):
                        hit += 1
                aggm["B2"][K].append(hit / len(it["agg_tg"]))
        # aggregate OURS-ceiling: union over ALL intents' B4sub queries (micro per target)
        for ri, it in enumerate(items):
            qs = it.get("oursq", [])
            if not qs:
                continue
            for K in ks:
                hit = 0
                for t in it["agg_tg"]:
                    pl = it["pool_for"][t]
                    covered = any(t in topk_bge(qe, pl, K) for qe in qs)
                    hit += 1 if covered else 0
                aggm["ours_B4sub"][K].append(hit / len(it["agg_tg"]))
        return per, aggm, len(items)

    for which, label in [("A", "PROTOCOL A — RERANK (current-impression clicks / current pool) [PRIMARY, comparable]"),
                         ("B", "PROTOCOL B — RETRIEVAL micro (next-5 clicks, each judged in its OWN source screen)")]:
        per, aggm, nrows = run_protocol(which)
        print("\n" + "=" * 72)
        print(label + f"   (n_rows={nrows:,})")
        print("=" * 72)
        print(f"\nAGGREGATE Recall@K (system total coverage; single query for B1/B2, union for ours):  {hdr}")
        print(f"  {'B1 flat (BGE)':18s} " + "  ".join(f"{np.mean(aggm['B1'][k]):.3f}" for k in ks))
        print(f"  {'B2 RecR1 (BM25)':18s} " + "  ".join(f"{np.mean(aggm['B2'][k]):.3f}" for k in ks))
        print(f"  {'OURS-ceiling union':18s} " + "  ".join(f"{np.mean(aggm['ours_B4sub'][k]):.3f}" for k in ks)
              + "   (B4-sub queries, union over intents = multi-intent coverage upper bound)")
        for m, name in [("B3", "B3 prompt-engineered (per source, micro)"),
                        ("B4cat", "B4 CEILING category ~div=high (per source, micro)"),
                        ("B4sub", "B4 CEILING subcategory ~div=low (per source, micro)")]:
            print(f"\n{name}:  {hdr}")
            for s in SOURCES:
                vals = per[m][s]
                if vals[ks[0]]:
                    print(f"  {s:14s} " + "  ".join(f"{np.mean(vals[k]):.3f}" for k in ks))
    print("\n[A = MIND-standard reranking (comparable). B = retrieval micro: each next-5 target "
          "judged in its OWN source screen, union over an intent's queries. B4 = ceiling.]")


if __name__ == "__main__":
    main()
