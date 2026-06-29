"""Step 4 — three training-free retrieval baselines on the 11-14 held-out eval set.

Time split (dev was discarded; we split train internally):
    corpus period : impressions on 11-09 .. 11-13  (used only to know what news exist early)
    eval set      : impressions on 11-14            (held-out; we score retrieval here)

Retrieval corpus = ALL news rendered as metadata-enriched text
(category + subcategory + title + abstract + entity labels) and encoded once.
Leakage guard at SCORING time: a retrieved news only counts if it could plausibly exist at
eval time — i.e. first_seen_time < eval_day_end. In practice every eval-day target IS an
eval-day news, so we keep the corpus full but never reward retrieving a *future* (post-eval)
news. Since all data ends 11-14, this is automatically satisfied; we still assert it.

Baselines:
    B1 flat + BM25 : query = concatenated history titles (profile text) → BM25. target = ALL clicks.
    B2 flat + BGE  : same profile text → BGE dense.                        target = ALL clicks.
    B3 DMQR templates: 4 fixed per-source template queries → BGE dense, top-20 each.
                       Each source's retrieval scored against THAT source's Step-2 target.
                       Aggregated B3 = union of 4 retrievals scored against ALL clicks.

Metrics: Recall@20, NDCG@20.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from sft_common import build_news_doc_texts, load_entity_labels, simple_tokenize  # noqa: E402

SEED = 42
np.random.seed(SEED)

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time()-_T0:6.1f}s] {msg}", flush=True)


class FastBM25:
    """Inverted-index Okapi BM25. Scores only docs containing a query term (≈100x faster than
    rank_bm25's dense per-query loop over the full corpus). Query-term frequency is ignored
    (standard Okapi), so deduped query tokens are equivalent."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_docs)
        self.doc_len = np.array([len(d) for d in tokenized_docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        # postings: term -> list of (doc_id, term_freq)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        from collections import Counter
        for did, toks in enumerate(tokenized_docs):
            for term, tf in Counter(toks).items():
                self.postings.setdefault(term, []).append((did, tf))
        # idf per term (Okapi, with +1 smoothing to keep non-negative)
        self.idf: dict[str, float] = {}
        for term, plist in self.postings.items():
            df = len(plist)
            self.idf[term] = float(np.log(1 + (self.n_docs - df + 0.5) / (df + 0.5)))
        # precompute postings as arrays for speed
        self.post_arr: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, plist in self.postings.items():
            dids = np.fromiter((p[0] for p in plist), dtype=np.int64, count=len(plist))
            tfs = np.fromiter((p[1] for p in plist), dtype=np.float32, count=len(plist))
            self.post_arr[term] = (dids, tfs)

    def get_scores(self, query_terms: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in set(query_terms):
            arr = self.post_arr.get(term)
            if arr is None:
                continue
            dids, tfs = arr
            idf = self.idf[term]
            dl = self.doc_len[dids]
            denom = tfs + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            scores[dids] += idf * (tfs * (self.k1 + 1)) / denom
        return scores


def load_config(project_root: Path) -> dict:
    with open(project_root / "config.yaml") as f:
        return yaml.safe_load(f)


def parse_impressions(s: str) -> list[tuple[str, int]]:
    if not s:
        return []
    out = []
    for tok in s.split():
        dash = tok.rfind("-")
        if dash <= 0:
            continue
        try:
            out.append((tok[:dash], int(tok[dash + 1 :])))
        except ValueError:
            continue
    return out


def parse_history(s: str) -> list[str]:
    return s.split() if s else []


# ---------- metrics ----------

def recall_at_k(retrieved: list[str], targets: set[str], k: int) -> float:
    if not targets:
        return float("nan")  # N/A — caller filters
    topk = retrieved[:k]
    hit = sum(1 for r in topk if r in targets)
    return hit / len(targets)


def ndcg_at_k(retrieved: list[str], targets: set[str], k: int) -> float:
    if not targets:
        return float("nan")
    dcg = 0.0
    for i, r in enumerate(retrieved[:k]):
        if r in targets:
            dcg += 1.0 / np.log2(i + 2)
    # ideal: all targets at the top
    ideal_hits = min(len(targets), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def mean_ignore_nan(xs: list[float]) -> float:
    arr = np.array([x for x in xs if not np.isnan(x)], dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def main() -> None:
    project_root = Path("/Users/jcliang/Desktop/Project")
    cfg = load_config(project_root)
    bcfg = cfg["baselines"]
    k = int(bcfg["topk"])
    eval_day = pd.Timestamp(bcfg["eval_day"]).normalize()

    print("Loading processed data...")
    behaviors = pd.read_parquet(project_root / cfg["paths"]["behaviors_parquet"])
    news_meta = pd.read_parquet(project_root / cfg["paths"]["news_meta_parquet"])
    first_seen = pd.read_parquet(project_root / cfg["paths"]["news_first_seen_parquet"])
    targets = pd.read_parquet(project_root / cfg["paths"]["targets_parquet"])

    # ---------- corpus ----------
    news_meta = news_meta.reset_index(drop=True)
    news_ids = news_meta["news_id"].tolist()
    id2row = {nid: i for i, nid in enumerate(news_ids)}
    titles = news_meta["title"].fillna("").tolist()
    docs = build_news_doc_texts(news_meta, cfg, load_entity_labels(cfg))
    cat_of = dict(zip(news_meta["news_id"], news_meta["category"]))
    title_of = dict(zip(news_meta["news_id"], titles))
    print(f"  corpus size (all news): {len(docs):,}")

    # Leakage guard: which corpus rows are 'eligible' at eval time (first_seen < eval_day_end)?
    fs_of = dict(zip(first_seen["news_id"], pd.to_datetime(first_seen["first_seen_time"])))
    eval_day_end = eval_day + pd.Timedelta(days=1)
    eligible_mask = np.zeros(len(news_ids), dtype=bool)
    n_no_fs = 0
    for i, nid in enumerate(news_ids):
        fs = fs_of.get(nid)
        if fs is None:
            n_no_fs += 1
            eligible_mask[i] = False  # never appeared in any impression → cannot be a click target
        else:
            eligible_mask[i] = fs < eval_day_end
    print(f"  eligible corpus rows (first_seen < {eval_day_end.date()}): {int(eligible_mask.sum()):,} "
          f"({n_no_fs:,} news never seen in impressions → excluded)")

    # ---------- eval set ----------
    behaviors["day"] = behaviors["time"].dt.normalize()
    eval_beh = behaviors[behaviors["day"] == eval_day].reset_index(drop=True)
    max_eval = int(bcfg.get("max_eval_impressions", 0))
    if max_eval and len(eval_beh) > max_eval:
        eval_beh = eval_beh.sample(n=max_eval, random_state=SEED).reset_index(drop=True)
    print(f"  eval impressions (day {eval_day.date()}): {len(eval_beh):,}")

    # targets lookup by impression_id (Step 2)
    tg_by_imp = targets.set_index("impression_id")
    src_cols = {
        "trending": "trending_target",
        "personalized": "personalized_target",
        "exploratory": "exploratory_target",
        "zeitgeist": "zeitgeist_target",
    }

    # ---------- build retriever ----------
    log("Loading BGE retriever (downloads ~440MB on first run)...")
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  device: {device}")
    model = SentenceTransformer(bcfg["retriever_model"], device=device)

    # ---------- build eval features (no torch/faiss needed) ----------
    hist_max = int(bcfg["history_titles_max"])
    profile_texts = []
    all_click_targets: list[set[str]] = []
    per_src_targets: dict[str, list[set[str]]] = {s: [] for s in src_cols}
    top_categories = []  # for B3 template filling
    cand_lists: list[list[str]] = []  # per-impression candidate news (for in-impression rerank)

    for _, row in eval_beh.iterrows():
        imp_id = int(row["impression_id"])
        hist = parse_history(row["history"])
        htitles = [title_of.get(h, "") for h in hist[-hist_max:]]
        htitles = [t for t in htitles if t]
        profile_texts.append(" ".join(htitles) if htitles else "news")

        hcats = [cat_of.get(h) for h in hist if cat_of.get(h)]
        top_categories.append(pd.Series(hcats).mode().iloc[0] if hcats else "news")

        imp_items = parse_impressions(row["impressions"])
        cand_lists.append([nid for nid, _ in imp_items])
        clicks = {nid for nid, lab in imp_items if lab == 1}
        all_click_targets.append(clicks)

        if imp_id in tg_by_imp.index:
            trow = tg_by_imp.loc[imp_id]
            for s, col in src_cols.items():
                vals = trow[col]
                per_src_targets[s].append(set(vals.tolist()) if vals is not None else set())
        else:
            for s in src_cols:
                per_src_targets[s].append(set())

    templates = {
        "trending": "popular trending {cat} news right now",
        "personalized": "{cat} news similar to what I usually read",
        "exploratory": "interesting news outside my usual {cat} topics",
        "zeitgeist": "breaking news and current events happening today",
    }
    src_queries = {s: [templates[s].format(cat=top_categories[i]) for i in range(len(eval_beh))]
                   for s in src_cols}

    # ===================================================================
    # ALL TORCH ENCODING HAPPENS HERE, BEFORE faiss is ever imported.
    # faiss-cpu and torch each bundle their own libomp on macOS; calling a
    # torch encode AFTER faiss is initialised segfaults (OpenMP double-load).
    # So we finish every model.encode() up front, free the model, then faiss.
    # ===================================================================

    # corpus embeddings (cached: 65K-doc encode is the dominant cost, ~4 min)
    cache_dir = project_root / cfg["paths"]["processed_dir"] / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    corpus_hash = hashlib.md5(
        (bcfg["retriever_model"] + "|" + "\n".join(docs)).encode("utf-8")
    ).hexdigest()[:16]
    emb_cache = cache_dir / f"doc_emb_{corpus_hash}.npy"
    bs = int(bcfg["encode_batch_size"])
    if emb_cache.exists():
        log(f"Loading cached corpus embeddings: {emb_cache.name}")
        doc_emb = np.load(emb_cache)
    else:
        log("Encoding corpus (slow; cached after first run)...")
        doc_emb = model.encode(docs, batch_size=bs, normalize_embeddings=True,
                               show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
        np.save(emb_cache, doc_emb)
        log(f"  cached → {emb_cache.name}")

    # bge query instruction goes on the QUERY side only (corpus was encoded without it).
    qpref = bcfg.get("bge_query_prefix", "")

    log("Encoding eval profile texts (B2) ...")
    prof_emb = model.encode([qpref + p for p in profile_texts], batch_size=bs,
                            normalize_embeddings=True, show_progress_bar=False,
                            convert_to_numpy=True).astype(np.float32)

    log("Encoding 4 source template-query sets (B3) ...")
    src_emb = {}
    for s in src_cols:
        src_emb[s] = model.encode([qpref + q for q in src_queries[s]], batch_size=bs,
                                  normalize_embeddings=True, show_progress_bar=False,
                                  convert_to_numpy=True).astype(np.float32)

    # done with torch — free it
    del model
    import gc
    gc.collect()
    log("All encoding complete; releasing model.")

    # ---------- precompute raw scores (NO faiss; numpy matmul over L2-normalised embs) ----------
    # faiss-cpu and torch each bundle their own libomp on macOS and segfault when both are
    # active in one process, so we avoid faiss entirely. cosine == dot product here.
    news_ids_arr = np.array(news_ids, dtype=object)
    doc_emb_T = np.ascontiguousarray(doc_emb.T)  # (dim, n_docs)
    n_eval = len(eval_beh)

    # BM25 inverted index
    log("Building BM25 inverted index...")
    tokenized = [simple_tokenize(d) for d in docs]
    bm25 = FastBM25(tokenized, k1=float(bcfg["bm25_k1"]), b=float(bcfg["bm25_b"]))
    log(f"  BM25 ready ({len(bm25.postings):,} unique terms)")

    # Per-query dense sims are computed lazily per-row inside ranking helpers to keep memory low.
    def dense_sims(qvec: np.ndarray) -> np.ndarray:
        return qvec @ doc_emb_T  # (n_docs,)

    def rank_full(scores: np.ndarray, topk: int) -> list[str]:
        """Top-k over the whole eligible corpus."""
        masked = np.where(eligible_mask, scores, -np.inf)
        m = min(topk, len(masked) - 1)
        top = np.argpartition(-masked, m)[: topk]
        top = top[np.argsort(-masked[top])]
        return [news_ids[j] for j in top if not np.isneginf(masked[j])]

    def rank_in_impression(scores: np.ndarray, cands: list[str], topk: int) -> list[str]:
        """Rerank only within this impression's own candidate list (MIND-standard)."""
        scored = [(c, scores[id2row[c]]) for c in cands if c in id2row]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return [c for c, _ in scored[:topk]]

    # Precompute query token lists (B1) and per-source query strings already in src_queries.
    b1_qtokens = [list(dict.fromkeys(simple_tokenize(p))) for p in profile_texts]

    # accumulators: results[mode][baseline] = {"recall":[], "ndcg":[]}
    modes = bcfg.get("eval_modes", ["in_impression"])
    blank = lambda: {"recall": [], "ndcg": []}
    acc = {m: {"B1": blank(), "B2": blank(),
               "B3_agg": blank(),
               **{f"B3_{s}": blank() for s in src_cols}} for m in modes}

    log(f"Scoring {n_eval:,} impressions across modes={modes} ...")
    for i in range(n_eval):
        cands = cand_lists[i]
        tgt_all = all_click_targets[i]

        # --- raw scores for this impression ---
        bm25_scores = bm25.get_scores(b1_qtokens[i])           # (n_docs,)
        b2_scores = dense_sims(prof_emb[i])                    # (n_docs,)
        src_scores = {s: dense_sims(src_emb[s][i]) for s in src_cols}

        for m in modes:
            if m == "full_corpus":
                b1_retr = rank_full(bm25_scores, k)
                b2_retr = rank_full(b2_scores, k)
                src_retr = {s: rank_full(src_scores[s], k) for s in src_cols}
            else:  # in_impression
                b1_retr = rank_in_impression(bm25_scores, cands, k)
                b2_retr = rank_in_impression(b2_scores, cands, k)
                src_retr = {s: rank_in_impression(src_scores[s], cands, k) for s in src_cols}

            acc[m]["B1"]["recall"].append(recall_at_k(b1_retr, tgt_all, k))
            acc[m]["B1"]["ndcg"].append(ndcg_at_k(b1_retr, tgt_all, k))
            acc[m]["B2"]["recall"].append(recall_at_k(b2_retr, tgt_all, k))
            acc[m]["B2"]["ndcg"].append(ndcg_at_k(b2_retr, tgt_all, k))

            # B3 per-source vs that source's Step-2 target
            for s in src_cols:
                tgt_s = per_src_targets[s][i]
                acc[m][f"B3_{s}"]["recall"].append(recall_at_k(src_retr[s], tgt_s, k))
                acc[m][f"B3_{s}"]["ndcg"].append(ndcg_at_k(src_retr[s], tgt_s, k))

            # B3 aggregated via reciprocal-rank fusion of the 4 source lists, vs ALL clicks
            rrf = {}
            for s in src_cols:
                for rank_pos, nid in enumerate(src_retr[s]):
                    rrf[nid] = rrf.get(nid, 0.0) + 1.0 / (60 + rank_pos + 1)
            fused = [nid for nid, _ in sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)][:k]
            acc[m]["B3_agg"]["recall"].append(recall_at_k(fused, tgt_all, k))
            acc[m]["B3_agg"]["ndcg"].append(ndcg_at_k(fused, tgt_all, k))

        if (i + 1) % 5000 == 0:
            log(f"  scored {i+1:,}/{n_eval:,}")
    log("Scoring complete.")

    # ---------- assemble results ----------
    def pack(d):
        return {"recall@20": mean_ignore_nan(d["recall"]),
                "ndcg@20": mean_ignore_nan(d["ndcg"]),
                "n_scored": int(sum(1 for x in d["recall"] if not np.isnan(x)))}

    cand_sizes = np.array([len(c) for c in cand_lists])
    results = {
        "config": {
            "eval_day": str(eval_day.date()),
            "n_eval_impressions": int(n_eval),
            "topk": k,
            "retriever": bcfg["retriever_model"],
            "corpus_size": len(docs),
            "eligible_corpus": int(eligible_mask.sum()),
            "eval_modes": modes,
            "candidates_per_impression": {
                "mean": float(cand_sizes.mean()), "median": float(np.median(cand_sizes)),
                "frac_le_20": float((cand_sizes <= k).mean()),
            },
        },
        "modes": {},
    }
    for m in modes:
        results["modes"][m] = {
            "B1_flat_bm25": pack(acc[m]["B1"]),
            "B2_flat_bge": pack(acc[m]["B2"]),
            "B3_dmqr": {
                "aggregated": pack(acc[m]["B3_agg"]),
                "per_source": {s: pack(acc[m][f"B3_{s}"]) for s in src_cols},
            },
        }

    out_path = project_root / cfg["paths"]["baseline_results_json"]
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # ---------- print ----------
    print("\n" + "=" * 68)
    print("STEP 4 — BASELINE RESULTS")
    print("=" * 68)
    print(f"eval day {eval_day.date()}  |  {n_eval:,} impressions  |  top-{k}")
    print(f"candidates/impression: mean {cand_sizes.mean():.1f}, median {np.median(cand_sizes):.0f}, "
          f"{(cand_sizes<=k).mean():.0%} have ≤{k} (→ in-impr Recall@{k} trivially high there)")

    mode_titles = {
        "in_impression": "MODE A — in-impression rerank (MIND-standard; PRIMARY)",
        "full_corpus": "MODE B — full-corpus retrieval (spec §5 literal; appendix)",
    }
    for m in modes:
        r = results["modes"][m]
        print("\n" + "-" * 68)
        print(mode_titles.get(m, m))
        print("-" * 68)
        print(f"{'':22s}{'Recall@20':>12s}{'NDCG@20':>12s}")
        print(f"{'B1 flat+BM25':22s}{r['B1_flat_bm25']['recall@20']:>12.4f}{r['B1_flat_bm25']['ndcg@20']:>12.4f}")
        print(f"{'B2 flat+BGE':22s}{r['B2_flat_bge']['recall@20']:>12.4f}{r['B2_flat_bge']['ndcg@20']:>12.4f}")
        print(f"{'B3 DMQR (agg)':22s}{r['B3_dmqr']['aggregated']['recall@20']:>12.4f}{r['B3_dmqr']['aggregated']['ndcg@20']:>12.4f}")
        for s in ["trending", "personalized", "exploratory", "zeitgeist"]:
            d = r["B3_dmqr"]["per_source"][s]
            note = "  ← expect highest" if s == "personalized" else ("  ← expect lowest" if s == "exploratory" else "")
            print(f"  ├ {s:18s}{d['recall@20']:>12.4f}{d['ndcg@20']:>12.4f}  (n={d['n_scored']:,}){note}")

        # sanity checks (use NDCG for the in-impression mode — Recall is confounded by |cand|≤20)
        print("  SANITY:")
        metric = "ndcg@20" if m == "in_impression" else "recall@20"
        b1v, b2v = r["B1_flat_bm25"][metric], r["B2_flat_bge"][metric]
        print(f"    B2 >= B1 on {metric}?  {b2v:.4f} >= {b1v:.4f}  "
              f"→ {'OK' if b2v >= b1v else 'VIOLATED'}")
        pe = r["B3_dmqr"]["per_source"]["personalized"][metric]
        ee = r["B3_dmqr"]["per_source"]["exploratory"][metric]
        print(f"    Personalized >= Exploratory on {metric}?  {pe:.4f} >= {ee:.4f}  "
              f"→ {'OK' if pe >= ee else 'VIOLATED'}")
    print("=" * 68)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
