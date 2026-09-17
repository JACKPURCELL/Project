"""Shared Qwen3 embedding text rendering, HTTP client, and cache loading."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from sft_common import load_config, load_entity_labels, ppath

MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
MAX_ABSTRACT_CHARS = 1200
QUERY_TASK = (
    "Given a natural-language description of a user's intent-specific news preference, "
    "retrieve the news articles they are most likely to click."
)


def clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return " ".join(str(value).replace("_", " ").split())


def truncate_words(text: str, max_chars: int) -> str:
    if len(text) <= int(max_chars):
        return text
    return text[: int(max_chars)].rsplit(" ", 1)[0]


def entity_text(value: Any, labels: dict[str, str]) -> str:
    if value is None:
        return ""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple, set)):
        return ""
    return "; ".join(labels.get(str(eid), str(eid)) for eid in value if str(eid))


def build_news_documents(news_meta: pd.DataFrame) -> tuple[list[str], list[str]]:
    cfg = load_config()
    labels = load_entity_labels(cfg)
    ids, docs = [], []
    for r in news_meta.itertuples(index=False):
        ids.append(str(r.news_id))
        fields = [
            ("Category", clean_text(getattr(r, "category", ""))),
            ("Subcategory", clean_text(getattr(r, "subcategory", ""))),
            ("Title", clean_text(getattr(r, "title", ""))),
            ("Abstract", truncate_words(clean_text(getattr(r, "abstract", "")), MAX_ABSTRACT_CHARS)),
            ("Entities", entity_text(getattr(r, "entity_ids", []), labels)),
        ]
        docs.append("\n".join(f"{name}: {value}" for name, value in fields if value))
    return ids, docs


def query_input(query: str) -> str:
    return f"Instruct: {QUERY_TASK}\nQuery: {query.strip()}"


def normalize(embeddings: np.ndarray) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class EmbeddingClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 300.0,
        retries: int = 3,
    ) -> None:
        self.base_url = (base_url or os.environ.get("MIND_EMBEDDING_URL", "http://127.0.0.1:8001")).rstrip("/")
        self.model = model or os.environ.get("MIND_EMBEDDING_MODEL", MODEL_NAME)
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.session = requests.Session()

    def health(self) -> dict:
        response = self.session.get(f"{self.base_url}/v1/models", timeout=30)
        response.raise_for_status()
        return response.json()

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        payload = {"model": self.model, "input": texts, "encoding_format": "float"}
        error: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = self.session.post(
                    f"{self.base_url}/v1/embeddings",
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                body = response.json()
                ordered = sorted(body["data"], key=lambda row: int(row["index"]))
                return normalize(np.asarray([row["embedding"] for row in ordered], dtype=np.float32))
            except Exception as exc:  # noqa: BLE001
                error = exc
                if attempt + 1 < self.retries:
                    time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"embedding request failed after {self.retries} attempts: {error}")


class NewsEmbeddingCache:
    def __init__(self, cache_dir: str | Path | None = None) -> None:
        root = Path(cache_dir or os.environ.get(
            "MIND_NEWS_EMBEDDING_CACHE",
            str(Path(__file__).resolve().parents[3] / "artifacts/catalog_indexes/mind"),
        ))
        ids_path = root / "news_ids.npy"
        emb_path = root / "news_embeddings.npy"
        if not ids_path.exists() or not emb_path.exists():
            raise FileNotFoundError(f"missing news embedding cache in {root}")
        self.ids = np.load(ids_path, allow_pickle=False).astype(str)
        self.embeddings = np.load(emb_path, mmap_mode="r")
        self.index = {nid: i for i, nid in enumerate(self.ids.tolist())}
        meta_path = root / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    def get(self, news_ids: list[str]) -> tuple[list[str], np.ndarray]:
        found_ids, indices = [], []
        for nid in news_ids:
            idx = self.index.get(str(nid))
            if idx is not None:
                found_ids.append(str(nid))
                indices.append(idx)
        if not indices:
            return [], np.zeros((0, int(self.meta.get("dimension", 0))), dtype=np.float32)
        return found_ids, np.asarray(self.embeddings[indices], dtype=np.float32)


def default_news_meta() -> pd.DataFrame:
    cfg = load_config()
    return pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"]))
