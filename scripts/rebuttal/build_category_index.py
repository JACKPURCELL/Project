"""Embed a category's retrieval pool with Qwen3-Embedding-4B, using the task's own document text."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("/home/ubuntu/Project"); sys.path.insert(0, str(ROOT / "src"))
from amazon_qwen_embedding import EmbeddingClient, product_document  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", required=True)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--max-document-tokens", type=int, default=480)
a = ap.parse_args()
pool = pd.read_parquet(ROOT / f"data/processed/{a.prefix}_item_pool.parquet")
ids = pool["item_id"].astype(str).tolist()
docs = [product_document(r) for r in pool.itertuples(index=False)]
# Beauty's precompute truncates to 480 tokens with the model's own tokenizer; the served model
# has max_model_len=512 and rejects anything longer outright. Same budget here, or the two
# indices would differ by more than the category.
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-4B", local_files_only=True,
                                    trust_remote_code=True)
docs = [tok.decode(tok(t, add_special_tokens=False, truncation=True,
                       max_length=a.max_document_tokens)["input_ids"], skip_special_tokens=True)
        for t in docs]
print(f"{len(ids):,} docs, mean {np.mean([len(d) for d in docs]):.0f} chars "
      f"(truncated to {a.max_document_tokens} tokens)", flush=True)
cli = EmbeddingClient(); out = []
t0 = time.time()
for b in range(0, len(docs), a.batch):
    out.append(np.asarray(cli.embed(docs[b:b + a.batch]), dtype=np.float32))
    if (b // a.batch) % 20 == 0:
        done = min(b + a.batch, len(docs))
        print(f"  {done:,}/{len(docs):,} | {done/(time.time()-t0):.0f} docs/s", flush=True)
emb = np.concatenate(out)
d = ROOT / f"data/processed/{a.prefix}_qwen3_embedding_4b"; d.mkdir(parents=True, exist_ok=True)
np.save(d / "item_embeddings.npy", emb)
np.save(d / "item_ids.npy", np.asarray(ids, dtype=f"<U{max(len(i) for i in ids)}"))
(d / "meta.json").write_text(json.dumps(
    {"model": "Qwen/Qwen3-Embedding-4B", "items": len(ids), "dimension": int(emb.shape[1]),
     "normalized": True, "documents": f"{a.prefix}_item_pool.parquet via product_document()"}, indent=1))
print(f"wrote {d}/item_embeddings.npy {emb.shape} in {(time.time()-t0)/60:.1f} min")
