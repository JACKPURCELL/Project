"""Retriever-side helpers for Amazon-C4: the 1,058,417-item catalogue and the query encoder.

Same contract as `esci_qwen_embedding`, with one difference that matters at this scale. The index
is written as float16 to keep it at 5.4 GB on disk, but numpy has no BLAS path for float16, so
scoring straight off the fp16 memmap runs an order of magnitude slower than sgemv. `CatalogEmbeddings`
therefore prefers a float32 sibling file (`item_embeddings_f32.npy`, 10.8 GB) when one exists and
falls back to fp16 otherwise, and `ensure_f32()` writes that sibling once. Both are memory-mapped,
so the reward workers share a single copy through the page cache instead of each paying the RAM.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from amazon_qwen_embedding import EmbeddingClient, normalize, query_input  # noqa: F401

MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
DEFAULT_CACHE = "/home/ubuntu/Project/data/processed/c4_qwen3_embedding_4b"


def cache_root(cache_dir: str | None = None) -> Path:
    return Path(cache_dir or os.environ.get("C4_PRODUCT_EMBEDDING_CACHE", DEFAULT_CACHE))


def ensure_f32(cache_dir: str | None = None, chunk: int = 100_000) -> Path:
    """Materialise the float32 sibling of the fp16 index, in chunks so peak RAM stays bounded."""
    root = cache_root(cache_dir)
    dst = root / "item_embeddings_f32.npy"
    if dst.exists():
        return dst
    src = np.load(root / "item_embeddings.npy", mmap_mode="r")
    out = np.lib.format.open_memmap(dst, mode="w+", dtype=np.float32, shape=src.shape)
    for i in range(0, len(src), chunk):
        out[i:i + chunk] = np.asarray(src[i:i + chunk], dtype=np.float32)
    out.flush()
    del out
    return dst


class CatalogEmbeddings:
    """The whole C4 catalogue, memory-mapped, for full-catalogue retrieval."""

    def __init__(self, cache_dir: str | None = None) -> None:
        path = cache_root(cache_dir)
        f32 = path / "item_embeddings_f32.npy"
        self.embeddings = np.load(f32 if f32.exists() else path / "item_embeddings.npy",
                                  mmap_mode="r")
        self.dtype = self.embeddings.dtype
        ids = np.load(path / "item_ids.npy", allow_pickle=False)
        self.item_ids = [str(x) for x in ids.tolist()]
        self.index_of = {pid: i for i, pid in enumerate(self.item_ids)}

    def rows_for(self, product_ids: list[str]) -> np.ndarray:
        rows = [self.index_of[str(pid)] for pid in product_ids if str(pid) in self.index_of]
        return np.asarray(rows, dtype=np.int64)

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        """Cosine similarity of one normalised query against the whole catalogue."""
        q = np.asarray(query_vector, dtype=self.dtype)
        return np.asarray(self.embeddings @ q, dtype=np.float32)
