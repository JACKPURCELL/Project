"""Build the Amazon-C4 item index with BLAIR (1,058,417 products).

BLAIR is the retriever Amazon-C4 shipped with and the one Rec-R1 reports on, so this index is what
puts our numbers in their coordinate system.

Document text is the dataset's own `metadata` field, **unmodified**. The Qwen index prepends
`Category: <category>` — a choice that helps a general-purpose embedder but would put us on a
different document representation than the benchmark, which is the one thing this index exists to
avoid. `--with-category` builds the other variant if the comparison is ever wanted.

Real C4 item text runs near BLAIR's 512-token limit, so a single GPU manages ~170 docs/s and a
1M pass takes an hour and a half. Encoding is therefore data-parallel: worker `i` owns the shards
where `s % n_workers == i`, eight processes on eight cards finish in about a tenth of that, and a
final `--merge-only` pass concatenates. Shards are written to a temp name and renamed, so a killed
worker never leaves a half-written shard for the merge to read.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
from blair_embedding import BlairEncoder, cache_root  # noqa: E402

DEFAULT_SRC = Path("/tmp/claude-1000/-home-ubuntu-Project/"
                   "bbf96907-d417-4883-9d1f-20e1aa1833bd/scratchpad/c4_items_1M.jsonl")


def load_items(path: Path, with_category: bool, limit: int):
    ids, docs = [], []
    for line in path.open():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except Exception:  # noqa: BLE001 — a handful of rows in the dump are malformed
            continue
        ids.append(o["item_id"])
        m = o.get("metadata", "")
        docs.append(f"Category: {o.get('category','')}\n{m}" if with_category else m)
        if limit and len(ids) >= limit:
            break
    return ids, docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--shard", type=int, default=25_000)
    ap.add_argument("--with-category", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    out = args.out or cache_root()
    out.mkdir(parents=True, exist_ok=True)

    ids, docs = load_items(args.items, args.with_category, args.limit)
    n_sh = -(-len(ids) // args.shard)
    print(f"{len(ids):,} items, {n_sh} shards", flush=True)
    t0 = time.time()

    if not args.merge_only:
        enc = BlairEncoder(dtype=args.dtype)
        mine = [s for s in range(n_sh) if s % args.n_workers == args.worker]
        done = 0
        for s in mine:
            f = out / f"emb_{s:04d}.npy"
            if f.exists():
                continue
            lo, hi = s * args.shard, min((s + 1) * args.shard, len(ids))
            tmp = out / f"emb_{s:04d}.tmp.npy"
            np.save(tmp, enc.encode(docs[lo:hi], batch=args.batch).astype(np.float32))
            tmp.rename(f)
            done += hi - lo
            print(f"  w{args.worker} shard {s} | {done:,} done | "
                  f"{done/(time.time()-t0):.0f} docs/s", flush=True)
        if args.n_workers > 1:
            print(f"worker {args.worker} done ({len(mine)} shards)", flush=True)
            return

    missing = [s for s in range(n_sh) if not (out / f"emb_{s:04d}.npy").exists()]
    if missing:
        raise SystemExit(f"cannot merge: {len(missing)} shards missing, first {missing[:5]}")

    emb = np.concatenate([np.load(out / f"emb_{s:04d}.npy") for s in range(n_sh)])
    assert len(emb) == len(ids), f"{len(emb)} embeddings for {len(ids)} ids"
    np.save(out / "item_embeddings.npy", emb)
    np.save(out / "item_ids.npy", np.asarray(ids, dtype=f"<U{max(len(i) for i in ids)}"))
    (out / "meta.json").write_text(json.dumps(
        {"n_items": len(ids), "dimension": int(emb.shape[1]), "dtype": "float32",
         "model": BlairEncoder.__module__ and __import__("os").environ.get(
             "BLAIR_MODEL", "hyp1231/blair-roberta-base"),
         "pooling": "cls", "normalised": True, "encode_dtype": args.dtype,
         "doc_format": "metadata with Category prefix" if args.with_category
                       else "raw metadata field (benchmark-faithful)"}, indent=1))
    for s in range(n_sh):
        (out / f"emb_{s:04d}.npy").unlink()
    print(f"wrote {out}/item_embeddings.npy {emb.shape} in {(time.time()-t0)/60:.0f} min")


if __name__ == "__main__":
    main()
