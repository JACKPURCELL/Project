"""SFT Step 4 — recall quality filter on JOINT rows with a frozen BGE retriever (spec §2.3).

Each joint row has 4 queries. For every intent that HAS a real target at that moment, build a
candidate pool (its targets + sampled negatives to candidate_pool_k), encode with frozen
BAAI/bge-base-en-v1.5 (CLS pooling, query-side instruction prefix), and mark that intent
passed iff >=min_hits of its targets are in the query's top-K. Intents with no target are not
validated (kept as-is — the model still must emit a query for them).

A row is KEPT if at least one target-bearing intent passes (keep_if_any_pass), else dropped.
Per-intent pass flags (pass_<source>) are stored so Step 5 can decide which queries to emit.

Run: python src/filter_by_recall.py            (full; GPU + cached corpus emb)
     python src/filter_by_recall.py --limit 1000   (smoke)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import SOURCES, load_config, ppath  # noqa: E402


def l2norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class BGEEncoder:
    def __init__(self, model_name, query_prefix, batch_size=64):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  loading {model_name} on {self.device} ...")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.query_prefix = query_prefix
        self.batch_size = batch_size

    def encode(self, texts, is_query):
        torch = self.torch
        texts = [(self.query_prefix + (t or "")) if is_query else (t or "") for t in texts]
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(texts[i:i + self.batch_size], padding=True, truncation=True,
                               max_length=256, return_tensors="pt").to(self.device)
                cls = self.model(**enc).last_hidden_state[:, 0]
                out.append(cls.cpu().numpy().astype(np.float32))
        return l2norm(np.concatenate(out, axis=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    rf = cfg["recall_filter"]
    rng = np.random.default_rng(int(cfg["seed"]))

    df = pd.read_parquet(ppath(paths["sft_pseudo_queries_parquet"]))
    if args.limit:
        df = df.head(args.limit).copy()
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"])).copy()
    news_meta["doc"] = (news_meta["title"].fillna("") + ". " + news_meta["abstract"].fillna("")).str.strip()
    all_ids = news_meta["news_id"].tolist()
    id_to_row = {nid: i for i, nid in enumerate(all_ids)}

    enc = BGEEncoder(rf["retriever_model"], rf["bge_query_prefix"], int(rf["encode_batch_size"]))
    cache_dir = ppath(paths["processed_dir"]) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_path = cache_dir / "bge_news_emb.npy"
    if emb_path.exists() and np.load(emb_path, mmap_mode="r").shape[0] == len(all_ids):
        print(f"  loading cached corpus embeddings {emb_path.name}")
        doc_emb = np.load(emb_path)
    else:
        print(f"  encoding corpus ({len(all_ids):,} news)...")
        doc_emb = enc.encode(news_meta["doc"].tolist(), is_query=False)
        np.save(emb_path, doc_emb)

    max_neg = int(rf["max_neg_pool"])
    neg_pool_idx = (np.arange(len(all_ids)) if max_neg <= 0
                    else rng.choice(len(all_ids), size=min(max_neg, len(all_ids)), replace=False))
    pool_k, topk, min_hits = int(rf["candidate_pool_k"]), int(rf["topk"]), int(rf["min_hits"])

    # Encode each source's queries once.
    q_emb = {s: enc.encode(df[f"query_{s}"].tolist(), is_query=True) for s in SOURCES}

    print("  scoring per-intent recall...")
    pass_cols = {f"pass_{s}": np.zeros(len(df), dtype=bool) for s in SOURCES}
    recall_cols = {f"recall_{s}": np.full(len(df), np.nan, dtype=np.float32) for s in SOURCES}
    has_cols = {f"has_{s}": np.zeros(len(df), dtype=bool) for s in SOURCES}

    tgt = {s: df[f"target_{s}"].tolist() for s in SOURCES}
    log_every = max(1, len(df) // 20)
    for i in range(len(df)):
        if i % log_every == 0:
            print(f"    {i:,}/{len(df):,}")
        for s in SOURCES:
            ids = [t for t in tgt[s][i] if t in id_to_row]
            if not ids:
                continue
            has_cols[f"has_{s}"][i] = True
            tgt_rows = [id_to_row[t] for t in ids]
            n_neg = max(0, pool_k - len(tgt_rows))
            negs = rng.choice(neg_pool_idx, size=min(n_neg, len(neg_pool_idx)), replace=False)
            pool_rows = np.unique(np.concatenate([np.array(tgt_rows), negs]))
            sims = doc_emb[pool_rows] @ q_emb[s][i]
            k = min(topk, len(pool_rows))
            top_set = set(pool_rows[np.argpartition(-sims, k - 1)[:k]].tolist())
            hits = sum(1 for tr in tgt_rows if tr in top_set)
            recall_cols[f"recall_{s}"][i] = hits / len(tgt_rows)
            pass_cols[f"pass_{s}"][i] = hits >= min_hits

    for c, v in {**pass_cols, **recall_cols, **has_cols}.items():
        df[c] = v
    # keep row if at least one target-bearing intent passed
    any_pass = np.zeros(len(df), dtype=bool)
    for s in SOURCES:
        any_pass |= df[f"pass_{s}"].values
    kept = df[any_pass].copy()
    kept.to_parquet(ppath(paths["sft_filtered_parquet"]), index=False)

    # ---- Report ----
    print("\n" + "=" * 72)
    print(f"STEP 4 — RECALL FILTER (joint; pool_k={pool_k}, top-{topk}, keep row if any intent passes)")
    print("=" * 72)
    print(f"input rows: {len(df):,} | kept rows: {len(kept):,} ({len(kept)/max(1,len(df)):.1%})")
    print("\nper-intent (among rows WITH that target):")
    print(f"{'intent':14s} {'#has-target':>12s} {'#pass':>8s} {'pass%':>7s} {'meanRecall(pass)':>17s}")
    for s in SOURCES:
        has = int(df[f"has_{s}"].sum())
        passed = int(df[f"pass_{s}"].sum())
        pr = passed / has if has else float("nan")
        mr = df.loc[df[f"pass_{s}"], f"recall_{s}"].mean() if passed else float("nan")
        print(f"{s:14s} {has:>12,d} {passed:>8,d} {pr:>6.1%} {mr:>17.3f}")
    if "sample_kind" in kept.columns:
        print("\nkept rows by sample_kind:")
        print(kept["sample_kind"].value_counts().to_string())
    print("=" * 72)


if __name__ == "__main__":
    main()
