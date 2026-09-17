"""Precompute normalized MIND news embeddings through a vLLM OpenAI embedding endpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mind_qwen_embedding import EmbeddingClient, MODEL_NAME, build_news_documents, default_news_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[3] / "artifacts/catalog_indexes/mind"))
    ap.add_argument("--base_url", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_rows", type=int, default=0)
    args = ap.parse_args()

    news_meta = default_news_meta()
    if args.max_rows:
        news_meta = news_meta.head(int(args.max_rows)).copy()
    news_ids, documents = build_news_documents(news_meta)
    client = EmbeddingClient(base_url=args.base_url, model=args.model)
    print(client.health())

    chunks = []
    for start in range(0, len(documents), int(args.batch_size)):
        end = min(len(documents), start + int(args.batch_size))
        chunks.append(client.embed(documents[start:end]).astype(np.float16))
        print(f"{end:,}/{len(documents):,}", flush=True)
    embeddings = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float16)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    max_id_len = max((len(x) for x in news_ids), default=1)
    np.save(out / "news_ids.npy", np.asarray(news_ids, dtype=f"<U{max_id_len}"), allow_pickle=False)
    np.save(out / "news_embeddings.npy", embeddings, allow_pickle=False)
    meta = {
        "model": args.model,
        "rows": len(news_ids),
        "dimension": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "dtype": str(embeddings.dtype),
        "normalized": True,
        "document_fields": ["category", "subcategory", "title", "abstract", "entity_labels"],
        "max_abstract_chars": 1200,
        "query_instruction_only": True,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
