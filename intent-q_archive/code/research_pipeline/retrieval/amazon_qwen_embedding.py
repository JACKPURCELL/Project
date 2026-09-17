"""Qwen3 embedding client and Amazon Beauty item cache."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import requests

MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
QUERY_TASK = (
    "Given a natural-language description of products a shopper may purchase next, "
    "retrieve the most relevant Beauty and Personal Care product listings."
)


def clean_text(value: object) -> str:
    if value is None:
        return ""
    return " ".join(str(value).replace("_", " ").split())


def truncate_text(value: object, max_chars: int) -> str:
    text = clean_text(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0]


def product_document(row: object) -> str:
    fields = [
        ("Category", clean_text(getattr(row, "category_path", ""))),
        ("Brand", clean_text(getattr(row, "brand", ""))),
        ("Title", clean_text(getattr(row, "title", ""))),
        ("Features", truncate_text(getattr(row, "features", ""), 1100)),
        ("Description", truncate_text(getattr(row, "description", ""), 500)),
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
            "AMAZON_EMBEDDING_URL", "http://127.0.0.1:8001"
        )).rstrip("/")
        self.model = os.environ.get("AMAZON_EMBEDDING_MODEL", MODEL_NAME)
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        self._tok = None

    def _clip(self, text: str, limit: int = 440) -> str:
        """Clip to the server's context window instead of letting the request 400 out.

        A word budget is not a safe proxy: degenerate model output tokenises at well under two
        characters per token, so a 220-word query reached 1052 tokens and killed the whole run.
        Well-formed queries are far below the limit, so this only fires on pathological text.
        """
        if len(text) < limit:            # cheap guard: fewer chars than tokens is impossible
            return text
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        ids = self._tok(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= limit else self._tok.decode(ids[:limit])

    def health(self) -> dict:
        response = self.session.get(f"{self.base_url}/v1/models", timeout=30)
        response.raise_for_status()
        return response.json()

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        payload = {"model": self.model, "input": [self._clip(t) for t in texts],
                   "encoding_format": "float"}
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
                if attempt + 1 < self.retries:
                    time.sleep(attempt + 1)
        raise RuntimeError(f"embedding request failed after {self.retries} attempts: {error}")


class ProductEmbeddingCache:
    def __init__(self, cache_dir: str | Path | None = None) -> None:
        root = Path(cache_dir or os.environ.get(
            "AMAZON_PRODUCT_EMBEDDING_CACHE",
            str(Path(__file__).resolve().parents[3] / "artifacts/catalog_indexes/amazon"),
        ))
        self.ids = np.load(root / "item_ids.npy", allow_pickle=False).astype(str)
        self.embeddings = np.load(root / "item_embeddings.npy", mmap_mode="r")
        self.index = {item_id: idx for idx, item_id in enumerate(self.ids.tolist())}
        meta_path = root / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    def target_index(self, item_id: str) -> int | None:
        return self.index.get(str(item_id))
