"""Build a BLAIR index for Beauty / ESCI / MIND, reusing each task's exact document text.

The point of this index is a controlled retriever swap: the *only* thing that may differ from the
Qwen3-Embedding-4B index is the encoder. Document strings are therefore built by importing each
task's own `product_document` / news-document code rather than being re-specified here — if the
text drifted, a difference in scores would no longer isolate the retriever.

Data-parallel across GPUs like the C4 builder: worker `i` owns shards where `s % n_workers == i`,
then a `--merge-only` pass concatenates.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
from blair_embedding import BlairEncoder  # noqa: E402


def load_amazon() -> tuple[list[str], list[str]]:
    from amazon_qwen_embedding import product_document
    pool = pd.read_parquet(ROOT / "data/processed/amazon_paper_seq_lucene_meta/item_pool.parquet",
                           columns=["item_id"])["item_id"].astype(str).tolist()
    docs = pd.read_parquet(ROOT / "data/processed/amazon_v2/amazon_v2_item_docs.parquet")
    docs["item_id"] = docs["item_id"].astype(str)
    docs = docs.set_index("item_id").reindex(pool).reset_index()
    return pool, [product_document(r) for r in docs.itertuples(index=False)]


def load_esci() -> tuple[list[str], list[str]]:
    from esci_qwen_embedding import product_document
    docs = (pd.read_parquet(ROOT / "data/processed/esci_item_meta.parquet")
            .drop_duplicates("product_id").reset_index(drop=True))
    return (docs["product_id"].astype(str).tolist(),
            [product_document(r) for r in docs.itertuples(index=False)])


def load_mind() -> tuple[list[str], list[str]]:
    """MIND news text via the task's own builder — entity labels and truncation included."""
    from mind_qwen_embedding import build_news_documents, default_news_meta
    return build_news_documents(default_news_meta())


LOADERS = {"amazon": load_amazon, "esci": load_esci, "mind": load_mind}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(LOADERS), required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--shard", type=int, default=10_000)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()
    out = a.out or ROOT / f"data/processed/{a.task}_blair_roberta_large"
    out.mkdir(parents=True, exist_ok=True)

    ids, docs = LOADERS[a.task]()
    n_sh = -(-len(ids) // a.shard)
    print(f"{a.task}: {len(ids):,} docs, {n_sh} shards", flush=True)
    t0 = time.time()

    if not a.merge_only:
        enc = BlairEncoder(dtype=a.dtype)
        for s in [x for x in range(n_sh) if x % a.n_workers == a.worker]:
            f = out / f"emb_{s:04d}.npy"
            if f.exists():
                continue
            lo, hi = s * a.shard, min((s + 1) * a.shard, len(ids))
            tmp = out / f"emb_{s:04d}.tmp.npy"
            np.save(tmp, enc.encode(docs[lo:hi], batch=a.batch).astype(np.float32))
            tmp.rename(f)
            print(f"  w{a.worker} shard {s} ({hi:,}) {(time.time()-t0):.0f}s", flush=True)
        if a.n_workers > 1:
            return

    missing = [s for s in range(n_sh) if not (out / f"emb_{s:04d}.npy").exists()]
    if missing:
        raise SystemExit(f"cannot merge: {len(missing)} shards missing, first {missing[:5]}")
    emb = np.concatenate([np.load(out / f"emb_{s:04d}.npy") for s in range(n_sh)])
    assert len(emb) == len(ids), f"{len(emb)} embeddings for {len(ids)} ids"
    np.save(out / "item_embeddings.npy", emb)
    np.save(out / "item_ids.npy", np.asarray(ids, dtype=f"<U{max(len(i) for i in ids)}"))
    (out / "meta.json").write_text(json.dumps(
        {"task": a.task, "n_items": len(ids), "dimension": int(emb.shape[1]),
         "model": "hyp1231/blair-roberta-large", "pooling": "cls", "normalised": True,
         "doc_source": "identical text to the task's Qwen index"}, indent=1))
    for s in range(n_sh):
        (out / f"emb_{s:04d}.npy").unlink()
    print(f"wrote {out}/item_embeddings.npy {emb.shape} in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
