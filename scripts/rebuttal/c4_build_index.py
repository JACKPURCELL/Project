"""Build the Amazon-C4 item index (1,058,417 products) with Qwen3-Embedding-4B.

One-time cost. Everything downstream — zero-shot arms, fusion, rank distributions — reads the
`.npy` this writes, exactly like the Beauty/ESCI caches.

Two things this has to get right:

* **Truncation.** The served embedding model has `max_model_len=512`, and C4 item metadata is
  `Title. Product Description …` blobs that routinely run past it. Documents are cut to 480 tokens
  with the model's own tokenizer (the same budget `precompute_amazon_product_embeddings.py` uses),
  so the title — which carries the product identity the queries never name — always survives.
* **Resumability.** A 1M-document pass is long enough that it must survive an interruption, so
  embeddings are flushed to shard files and a completed shard is never recomputed.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/ubuntu/Project")
import sys

sys.path.insert(0, str(ROOT / "src"))
from amazon_qwen_embedding import EmbeddingClient  # noqa: E402

DEFAULT_SRC = Path("/tmp/claude-1000/-home-ubuntu-Project/"
                   "bbf96907-d417-4883-9d1f-20e1aa1833bd/scratchpad/c4_items_1M.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/c4_qwen3_embedding_4b")
    ap.add_argument("--max-doc-tokens", type=int, default=480)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--shard", type=int, default=50_000)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only this many items")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-4B", local_files_only=True)

    ids, docs = [], []
    for line in args.items.open():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except Exception:  # noqa: BLE001 — a handful of rows in the dump are malformed
            continue
        # `category` first: it is the one clean structured field, and 6.7% of queries name it.
        ids.append(o["item_id"])
        docs.append(f"Category: {o.get('category','')}\n{o.get('metadata','')}")
        if args.limit and len(ids) >= args.limit:
            break
    print(f"{len(ids):,} items loaded", flush=True)

    client = EmbeddingClient()
    n_sh = -(-len(ids) // args.shard)
    t0 = time.time()
    for s in range(n_sh):
        f = args.out / f"emb_{s:04d}.npy"
        if f.exists():
            print(f"  shard {s}/{n_sh} cached", flush=True)
            continue
        lo, hi = s * args.shard, min((s + 1) * args.shard, len(ids))
        # Truncate with the model's own tokenizer: a character cut would sometimes leave a
        # multi-byte token split and always leaves the budget guessed rather than known.
        chunk = tok.batch_decode(
            [x[:args.max_doc_tokens] for x in
             tok(docs[lo:hi], add_special_tokens=False)["input_ids"]],
            skip_special_tokens=True)
        out = []
        for b in range(0, len(chunk), args.batch):
            out.append(np.asarray(client.embed(chunk[b:b + args.batch]), dtype=np.float16))
        np.save(f, np.concatenate(out))
        done = hi
        el = time.time() - t0
        print(f"  shard {s+1}/{n_sh} done | {done:,}/{len(ids):,} | {done/el:.0f} docs/s | "
              f"eta {(len(ids)-done)/max(1e-9, done/el)/60:.0f} min", flush=True)

    emb = np.concatenate([np.load(args.out / f"emb_{s:04d}.npy") for s in range(n_sh)])
    assert len(emb) == len(ids), f"{len(emb)} embeddings for {len(ids)} ids"
    np.save(args.out / "item_embeddings.npy", emb)
    np.save(args.out / "item_ids.npy", np.asarray(ids, dtype=f"<U{max(len(i) for i in ids)}"))
    (args.out / "meta.json").write_text(json.dumps(
        {"n_items": len(ids), "dimension": int(emb.shape[1]), "dtype": "float16",
         "max_doc_tokens": args.max_doc_tokens, "model": "Qwen/Qwen3-Embedding-4B",
         "doc_format": "Category: <category>\\n<metadata>, truncated by tokenizer"}, indent=1))
    for s in range(n_sh):
        (args.out / f"emb_{s:04d}.npy").unlink()
    print(f"wrote {args.out}/item_embeddings.npy {emb.shape} in {(time.time()-t0)/60:.0f} min")


if __name__ == "__main__":
    main()
