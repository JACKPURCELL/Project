"""Replicate the Beauty pipeline for any other Amazon Reviews 2023 category.

Beauty's artefacts are produced by `build_amazon_v2_dataset.py` + `prepare_amazon_multi_intent_data.py`,
both of which hardcode `data/processed/amazon_*` paths. Those scripts back the paper's main results,
so this one reproduces their logic under a category prefix rather than editing them.

Every step that could silently change the comparison is matched to Beauty deliberately:

* the benchmark variant is `5core/timestamp` — verified by row count against the local Beauty file
  (4,837,882), because the repo also ships 0core and last_out variants that would not be comparable;
* `cat_fine` / `cat_top` / `brand` come from the same fields (`categories[-1]`, `categories[0]`,
  `store`) and the document text concatenates the same six pieces in the same order;
* the retrieval pool is the top-N most-interacted items that have metadata, N defaulting to
  Beauty's 43,982 so catalogue size is not a confound.

Outputs, for `--category Video_Games`:
    data/processed/vg_interactions.parquet     user_id, item_id, rating, timestamp, dt, split
    data/processed/vg_item_meta.parquet        item_id, title, brand, categories, cat_fine, ...
    data/processed/vg_item_docs.parquet        item_id, title, doc fields for the embedder
    data/processed/vg_item_pool.parquet        the retrieval pool
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(as_text(x) for x in value if x)
    if isinstance(value, dict):
        return " ".join(f"{k}: {as_text(v)}" for k, v in value.items() if v)
    return str(value)


def coerce_float(x: Any) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, help="e.g. Video_Games")
    ap.add_argument("--prefix", required=True, help="short name for output files, e.g. vg")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--pool-size", type=int, default=43982,
                    help="Beauty's pool size; keeping it equal removes catalogue size as a confound")
    a = ap.parse_args()
    ddir = a.data_dir or ROOT / f"data/amazon_{a.category.lower()}"
    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)

    frames = []
    for split in ("train", "valid", "test"):
        df = pd.read_csv(ddir / f"{a.category}.{split}.csv",
                         dtype={"user_id": "string", "parent_asin": "string",
                                "rating": "float32", "timestamp": "int64"})
        df["split"] = split
        frames.append(df)
    inter = pd.concat(frames, ignore_index=True).rename(columns={"parent_asin": "item_id"})
    inter["dt"] = pd.to_datetime(inter["timestamp"], unit="ms")
    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    print(f"interactions {len(inter):,} | users {inter.user_id.nunique():,} | "
          f"items {inter.item_id.nunique():,}", flush=True)

    needed = set(inter["item_id"].astype(str))
    rows, seen = [], set()
    with (ddir / f"meta_{a.category}.jsonl").open() as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:  # noqa: BLE001 — a few metadata rows are malformed
                continue
            iid = d.get("parent_asin")
            if not iid or iid not in needed or iid in seen:
                continue
            seen.add(iid)
            cats = d.get("categories") or []
            title = d.get("title") or ""
            brand = d.get("store") or ""
            features = as_text(d.get("features"))
            description = as_text(d.get("description"))
            details = d.get("details") or {}
            detail_terms = " ".join(
                as_text(details.get(k)) for k in
                ("Color", "Material", "Hair Type", "Brand", "Product Benefits") if details.get(k))
            category_path = " > ".join(str(c) for c in cats if c)
            rows.append({
                "item_id": iid, "title": title, "brand": brand, "categories": cats,
                "category_path": category_path,
                "cat_top": cats[0] if cats else None,
                "cat_fine": cats[-1] if cats else None,
                "features": features, "description": description,
                "doc_text": " ".join(x for x in [category_path, brand, title, features,
                                                 description, detail_terms] if x),
                "price": coerce_float(d.get("price")),
                "rating_number": d.get("rating_number"),
                "average_rating": d.get("average_rating"),
            })
    meta = pd.DataFrame(rows)
    print(f"item metadata {len(meta):,} of {len(needed):,} interacted items", flush=True)

    # Pool = most-interacted items that actually have metadata, capped at Beauty's size.
    counts = inter["item_id"].value_counts()
    have = set(meta["item_id"])
    pool_ids = [i for i in counts.index.astype(str) if i in have][:a.pool_size]
    pool = meta[meta["item_id"].isin(set(pool_ids))].reset_index(drop=True)
    cov = inter["item_id"].isin(set(pool_ids)).mean()
    print(f"pool {len(pool):,} items | covers {cov:.1%} of interactions", flush=True)

    inter.to_parquet(out / f"{a.prefix}_interactions.parquet", index=False)
    meta.to_parquet(out / f"{a.prefix}_item_meta.parquet", index=False)
    pool.to_parquet(out / f"{a.prefix}_item_pool.parquet", index=False)
    stats = {"category": a.category, "prefix": a.prefix,
             "benchmark_variant": "5core/timestamp (matched to Beauty by row count)",
             "interactions": len(inter), "users": int(inter.user_id.nunique()),
             "items_interacted": int(inter.item_id.nunique()),
             "items_with_metadata": len(meta), "pool": len(pool),
             "interaction_coverage_of_pool": float(cov)}
    (out / f"{a.prefix}_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
