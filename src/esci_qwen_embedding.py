"""Qwen3 embedding client and ESCI product cache.

Mirrors amazon_qwen_embedding.py but for the ESCI shopping-queries dataset: the retrieval
pool is per-query (the ~20 judged products for that search query), so the cache holds all
products appearing in the selected E/S/C queries and is sliced per row.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import requests

MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
QUERY_TASK = (
    "Given a natural-language description of the products a shopper wants for a search query, "
    "retrieve the most relevant product listings."
)


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    if text.lower() == "nan":
        return ""
    return " ".join(text.replace("_", " ").split())


def truncate_text(value: object, max_chars: int) -> str:
    text = clean_text(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0]


def product_document(row: object) -> str:
    fields = [
        ("Brand", clean_text(getattr(row, "product_brand", ""))),
        ("Color", clean_text(getattr(row, "product_color", ""))),
        ("Title", clean_text(getattr(row, "product_title", ""))),
        ("Features", truncate_text(getattr(row, "product_bullet_point", ""), 1100)),
        ("Description", truncate_text(getattr(row, "product_description", ""), 500)),
    ]
    return "\n".join(f"{name}: {value}" for name, value in fields if value)


def query_input(query: str) -> str:
    return f"Instruct: {QUERY_TASK}\nQuery: {query.strip()}"


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


class EmbeddingClient:
    def __init__(self, base_url: str | None = None, timeout: float = 300.0, retries: int = 4) -> None:
        self.base_url = (base_url or os.environ.get(
            "ESCI_EMBEDDING_URL", os.environ.get("AMAZON_EMBEDDING_URL", "http://127.0.0.1:8001")
        )).rstrip("/")
        self.model = os.environ.get("ESCI_EMBEDDING_MODEL", MODEL_NAME)
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()

    def health(self) -> dict:
        response = self.session.get(f"{self.base_url}/v1/models", timeout=30)
        response.raise_for_status()
        return response.json()

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        payload = {"model": self.model, "input": texts, "encoding_format": "float"}
        error: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = self.session.post(
                    f"{self.base_url}/v1/embeddings", json=payload, timeout=self.timeout
                )
                if not response.ok:
                    raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
                rows = sorted(response.json()["data"], key=lambda row: int(row["index"]))
                return normalize(np.asarray([row["embedding"] for row in rows], dtype=np.float32))
            except Exception as exc:  # noqa: BLE001
                error = exc
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"embedding request failed after {self.retries} retries: {error}")


def _cache_root(cache_dir: str | None = None) -> Path:
    return Path(cache_dir or os.environ.get(
        "ESCI_PRODUCT_EMBEDDING_CACHE",
        "/home/ubuntu/Project/data/processed/esci_qwen3_embedding_4b",
    ))


class CatalogEmbeddings:
    """The whole ESCI product catalog, memory-mapped, for full-catalog retrieval.

    Memory-mapped rather than loaded so the reward workers share one copy through the page cache
    (205k x 2560 float32 = ~2.1 GB).
    """

    def __init__(self, cache_dir: str | None = None) -> None:
        path = _cache_root(cache_dir)
        self.embeddings = np.load(path / "item_embeddings.npy", mmap_mode="r")
        ids = np.load(path / "item_ids.npy", allow_pickle=False)
        self.item_ids = [str(x) for x in ids.tolist()]
        self.index_of = {pid: i for i, pid in enumerate(self.item_ids)}

    def rows_for(self, product_ids: list[str]) -> np.ndarray:
        """Catalog row indices for the given product ids (unknown ids dropped)."""
        rows = [self.index_of[str(pid)] for pid in product_ids if str(pid) in self.index_of]
        return np.asarray(rows, dtype=np.int64)

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        """Cosine similarity of one normalized query against the whole catalog."""
        return np.asarray(self.embeddings @ np.asarray(query_vector, dtype=np.float32),
                          dtype=np.float32)


class ProductEmbeddingCache(CatalogEmbeddings):
    """Backwards-compatible per-query-pool slicing view over the same cache."""

    def get(self, product_ids: list[str]) -> tuple[list[str], np.ndarray]:
        kept = [str(pid) for pid in product_ids if str(pid) in self.index_of]
        rows = self.rows_for(product_ids)
        if rows.size == 0:
            return [], np.empty((0, self.embeddings.shape[1]), dtype=np.float32)
        return kept, np.asarray(self.embeddings[rows], dtype=np.float32)
