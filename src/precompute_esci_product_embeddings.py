"""Precompute normalized Qwen3 embeddings for the ESCI product pool (E/S/C queries)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from esci_qwen_embedding import EmbeddingClient, product_document

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=Path, default=ROOT / "data/processed/esci_item_meta.parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/esci_qwen3_embedding_4b")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-document-tokens", type=int, default=480)
    args = parser.parse_args()

    docs = pd.read_parquet(args.meta).drop_duplicates("product_id").reset_index(drop=True)
    pool_ids = docs["product_id"].astype(str).tolist()
    texts = [product_document(row) for row in docs.itertuples(index=False)]
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-Embedding-4B", local_files_only=True, trust_remote_code=True
    )
    texts = [
        tokenizer.decode(
            tokenizer(text, add_special_tokens=False, truncation=True,
                      max_length=args.max_document_tokens)["input_ids"],
            skip_special_tokens=True,
        )
        for text in texts
    ]
    client = EmbeddingClient()
    print(json.dumps(client.health())[:500], flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    chunks = []
    for start in range(0, len(texts), args.batch_size):
        end = min(start + args.batch_size, len(texts))
        chunks.append(client.embed(texts[start:end]))
        if end == len(texts) or end % (args.batch_size * 20) == 0:
            print(f"embedded {end:,}/{len(texts):,}", flush=True)
    embeddings = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    max_len = max(len(item_id) for item_id in pool_ids)
    np.save(args.out / "item_ids.npy", np.asarray(pool_ids, dtype=f"<U{max_len}"))
    np.save(args.out / "item_embeddings.npy", embeddings)
    meta = {
        "model": client.model,
        "items": len(pool_ids),
        "dimension": int(embeddings.shape[1]),
        "normalized": True,
        "source": str(args.meta),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
