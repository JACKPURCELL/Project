"""Rebuild a category on the **2014** Amazon Reviews release, so our numbers can sit next to
GLoSS / GPT4Rec / P5 / LlamaRec, which all use that release and not the 2023 one.

Why this exists: `build_category_dataset.py` reads the 2023 benchmark's `{cat}.{split}.csv` +
`meta_{cat}.jsonl`. The 2014 release ships one 5-core review file and one metadata file with a
different schema, so this script produces the same four artefacts from those instead. Everything
downstream (`prepare_category_{multi_intent,single_query}_data.py`, `build_category_index.py`,
`category_transfer_eval.py`, `category_fusion_eval.py`) then runs unchanged under the new prefix.

What is matched to GLoSS (arXiv:2506.01910v2, their Table 4) so the comparison is real:

* the official **5-core** subset, i.e. the file they link from the 2014 index page;
* **leave-one-out by time**: the last interaction of each chronologically sorted user sequence is
  the test target, the one before it is validation, the rest is training;
* **the full catalogue is the retrieval pool** (no cap). Our 2023 runs cap the pool at Beauty's
  43,982 so that catalogue size cannot explain cross-category differences, but that cap is exactly
  what made the earlier GLoSS comparison unreadable: their Beauty catalogue is 12,094 items and
  ours was 3.6x larger. Here the pool is every interacted item that has metadata.

What cannot be matched, and shows up in the documents rather than the protocol: the 2014 metadata
has no `features` and no `details`, so `doc_text` is built from category path, brand, title and
description only. Beauty 2023 documents average 1,102 characters; these are shorter, and short
documents are the property most likely to hurt a method that matches generated descriptions
against document text (the same caveat we already carry for Steam at 206 characters).

Field mapping, 2014 -> our schema:
    reviewerID -> user_id      asin -> item_id       overall -> rating
    unixReviewTime (seconds) -> timestamp (milliseconds, to keep the 2023 convention)
    categories (list of paths) -> the longest path; cat_top = path[0], cat_fine = path[-1]
    brand -> brand             title -> title        description -> description

Outputs, for `--category Beauty --prefix b14`:
    data/processed/b14_interactions.parquet    user_id, item_id, rating, timestamp, dt, split
    data/processed/b14_item_meta.parquet       item_id, title, brand, categories, cat_fine, ...
    data/processed/b14_item_pool.parquet       the retrieval pool
    data/processed/b14_stats.json              statistics, to be checked against GLoSS Table 4
"""
from __future__ import annotations

import argparse
import ast
import gzip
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


def read_literal_gz(path: Path):
    """The 2014 metadata is one Python literal per line, not JSON: keys and strings are
    single-quoted, so `json.loads` fails on every row."""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield ast.literal_eval(line)
            except Exception:  # noqa: BLE001 - a few rows are malformed, same as the 2023 file
                continue


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, help="e.g. Beauty, Toys_and_Games")
    ap.add_argument("--prefix", required=True, help="short name for output files, e.g. b14")
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="directory holding reviews_{cat}_5.json.gz and meta_{cat}.json.gz")
    ap.add_argument("--pool-size", type=int, default=0,
                    help="0 = the whole catalogue, which is what GLoSS ranks against")
    ap.add_argument("--keep-untitled", action="store_true",
                    help="keep items whose metadata has no title. Dropping them is what reproduces "
                         "GLoSS Table 4 exactly on Beauty: the 7 untitled items carry 131 "
                         "interactions, which is precisely the gap between our first build "
                         "(12,101 items / 198,502 rows) and their reported 12,094 / 198,371.")
    a = ap.parse_args()
    ddir, out = a.data_dir, ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    with gzip.open(ddir / f"reviews_{a.category}_5.json.gz", "rt") as f:
        for line in f:
            d = json.loads(line)
            rows.append((d["reviewerID"], d["asin"], float(d.get("overall") or 0.0),
                         int(d["unixReviewTime"]) * 1000))
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
    inter = inter.astype({"user_id": "string", "item_id": "string",
                          "rating": "float32", "timestamp": "int64"})
    inter["dt"] = pd.to_datetime(inter["timestamp"], unit="ms")

    # Leave-one-out by time. `mergesort` keeps the file order for exact timestamp ties, which the
    # 2014 data has plenty of (its timestamps are day-resolution), so the split is deterministic.
    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    pos = inter.groupby("user_id").cumcount()
    n = inter.groupby("user_id")["item_id"].transform("size")
    inter["split"] = "train"
    inter.loc[pos == n - 1, "split"] = "test"
    inter.loc[(pos == n - 2) & (n >= 3), "split"] = "valid"
    print(f"interactions {len(inter):,} | users {inter.user_id.nunique():,} | "
          f"items {inter.item_id.nunique():,} | mean seq {len(inter)/inter.user_id.nunique():.2f}",
          flush=True)

    needed = set(inter["item_id"].astype(str))
    mrows, seen = [], set()
    for d in read_literal_gz(ddir / f"meta_{a.category}.json.gz"):
        iid = d.get("asin")
        if not iid or iid not in needed or iid in seen:
            continue
        seen.add(iid)
        paths = d.get("categories") or []
        if paths and isinstance(paths[0], list):
            path = max(paths, key=len)          # deepest available path = finest cat_fine
        else:
            path = [c for c in paths if c]
        title = d.get("title") or ""
        brand = d.get("brand") or ""
        description = as_text(d.get("description"))
        category_path = " > ".join(str(c) for c in path if c)
        mrows.append({
            "item_id": iid, "title": title, "brand": brand, "categories": list(path),
            "category_path": category_path,
            "cat_top": path[0] if path else None,
            "cat_fine": path[-1] if path else None,
            "features": "", "description": description,
            # Same field order as the 2023 builder; `features` and detail terms do not exist here.
            "doc_text": " ".join(x for x in [category_path, brand, title, description] if x),
            "price": coerce_float(d.get("price")),
            "rating_number": None, "average_rating": None,
        })
    meta = pd.DataFrame(mrows)
    print(f"item metadata {len(meta):,} of {len(needed):,} interacted items", flush=True)

    if not a.keep_untitled:
        untitled = set(meta.loc[meta["title"].fillna("").str.strip() == "", "item_id"])
        if untitled:
            dropped = int(inter["item_id"].isin(untitled).sum())
            meta = meta[~meta["item_id"].isin(untitled)].reset_index(drop=True)
            inter = inter[~inter["item_id"].isin(untitled)].reset_index(drop=True)
            # The split has to be recomputed: dropping a user's last purchase would otherwise
            # leave that user with no test target while an earlier row still says "train".
            inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)
            pos = inter.groupby("user_id").cumcount()
            n = inter.groupby("user_id")["item_id"].transform("size")
            inter["split"] = "train"
            inter.loc[pos == n - 1, "split"] = "test"
            inter.loc[(pos == n - 2) & (n >= 3), "split"] = "valid"
            print(f"dropped {len(untitled)} untitled items and {dropped:,} interactions -> "
                  f"{len(inter):,} rows | users {inter.user_id.nunique():,} | "
                  f"items {inter.item_id.nunique():,}", flush=True)

    counts = inter["item_id"].value_counts()
    have = set(meta["item_id"])
    pool_ids = [i for i in counts.index.astype(str) if i in have]
    if a.pool_size:
        pool_ids = pool_ids[:a.pool_size]
    pool = meta[meta["item_id"].isin(set(pool_ids))].reset_index(drop=True)
    cov = inter["item_id"].isin(set(pool_ids)).mean()
    doclen = pool["doc_text"].str.len()
    print(f"pool {len(pool):,} items | covers {cov:.1%} of interactions | "
          f"doc chars mean {doclen.mean():.0f} median {doclen.median():.0f}", flush=True)

    inter.to_parquet(out / f"{a.prefix}_interactions.parquet", index=False)
    meta.to_parquet(out / f"{a.prefix}_item_meta.parquet", index=False)
    pool.to_parquet(out / f"{a.prefix}_item_pool.parquet", index=False)
    stats = {"category": a.category, "prefix": a.prefix, "release": "Amazon Reviews 2014",
             "subset": "official 5-core", "split": "leave-one-out by time",
             "interactions": len(inter), "users": int(inter.user_id.nunique()),
             "items_interacted": int(inter.item_id.nunique()),
             "items_with_metadata": len(meta), "pool": len(pool),
             "mean_sequence_length": round(len(inter) / inter.user_id.nunique(), 2),
             "interaction_coverage_of_pool": float(cov),
             "doc_chars_mean": float(doclen.mean()), "doc_chars_median": float(doclen.median()),
             "cat_fine_values": int(meta["cat_fine"].nunique()),
             "brand_coverage": float((meta["brand"].fillna("") != "").mean())}
    (out / f"{a.prefix}_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
