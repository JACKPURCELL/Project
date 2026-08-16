"""Steam (SASRec's benchmark) in the same artefact shape as the Amazon categories.

Steam is the first non-Amazon dataset here, so the point is to change the data and nothing else.
Two mappings had to be chosen and both were decided from measured cardinality rather than taste:

* `cat_fine` <- `tags[0]`. Beauty's leaf categories number 545 over 207k items. Steam's `genres[0]`
  gives only 22 values at 89.8% coverage — far too coarse, and the 10% with no genre would drop out
  of three of the four intents. `tags[0]` gives 210 values at 99.5% coverage, roughly Beauty's
  items-per-category. `genres[0]` is kept as `cat_top`.
* `brand` <- `publisher`, falling back to `developer` (74.9% and 89.7% coverage separately, ~92%
  combined).

Two things about this dataset differ from Amazon and must be stated wherever its numbers appear:

* **There is no official split.** Amazon's benchmark ships train/valid/test; Steam does not, so this
  uses the leave-one-out-by-time protocol SASRec introduced with it (last interaction test,
  second-to-last valid).
* **There is no product description.** A Steam document is title + tags + publisher + specs, about
  150 characters against Beauty's 1,102. Our method generates natural-language descriptions to match
  against document text, so this is the property most likely to limit it — which is precisely why
  running it is informative rather than wasteful.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = Path("/tmp/claude-1000/-home-ubuntu-Project/"
               "bbf96907-d417-4883-9d1f-20e1aa1833bd/scratchpad")


def read_dicts(path: Path):
    """These dumps are Python dict reprs, one per line — not JSON."""
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield ast.literal_eval(line)
            except Exception:  # noqa: BLE001 — a handful of lines are truncated
                continue


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=Path, default=SCRATCH / "steam_games.json.gz")
    ap.add_argument("--reviews", type=Path, default=SCRATCH / "steam_reviews.json.gz")
    ap.add_argument("--prefix", default="st")
    ap.add_argument("--pool-size", type=int, default=43982, help="Beauty's pool size")
    ap.add_argument("--min-history", type=int, default=4,
                    help="users need history + valid + test")
    a = ap.parse_args()
    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for g in read_dicts(a.games):
        iid = g.get("id")
        if iid is None:
            continue
        tags = [str(t) for t in (g.get("tags") or []) if t]
        genres = [str(x) for x in (g.get("genres") or []) if x]
        specs = [str(s) for s in (g.get("specs") or []) if s]
        brand = g.get("publisher") or g.get("developer") or ""
        title = g.get("title") or g.get("app_name") or ""
        rows.append({
            "item_id": str(iid), "title": title, "brand": str(brand),
            "categories": genres, "category_path": " > ".join(genres),
            "cat_top": genres[0] if genres else None,
            "cat_fine": tags[0] if tags else (genres[0] if genres else None),
            "features": ", ".join(tags[:12]),
            "description": ", ".join(specs) + (f". Released {g.get('release_date')}"
                                               if g.get("release_date") else ""),
            "price": None, "rating_number": None, "average_rating": None,
        })
    meta = pd.DataFrame(rows).drop_duplicates("item_id").reset_index(drop=True)
    print(f"games {len(meta):,} | cat_fine {meta.cat_fine.nunique():,} | "
          f"brand {meta.brand.replace('', np.nan).nunique():,}", flush=True)

    inter = pd.DataFrame(
        [{"user_id": r["username"], "item_id": str(r["product_id"]), "dt": r["date"]}
         for r in read_dicts(a.reviews)
         if r.get("username") and r.get("product_id") and r.get("date")])
    inter["dt"] = pd.to_datetime(inter["dt"], errors="coerce")
    inter = inter.dropna(subset=["dt"])
    inter["timestamp"] = (inter["dt"].astype("int64") // 10**6)
    inter["rating"] = np.float32(1.0)
    print(f"interactions {len(inter):,} | users {inter.user_id.nunique():,} | "
          f"items {inter.item_id.nunique():,}", flush=True)

    # Leave-one-out by time, SASRec's protocol: the last interaction is test, the one before it
    # valid, the rest train. Ties on the day-level timestamp are broken by original order, which is
    # stable because the source file is ordered.
    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    inter["rank_from_end"] = inter.groupby("user_id").cumcount(ascending=False)
    n_per_user = inter.groupby("user_id")["item_id"].transform("size")
    inter = inter[n_per_user >= a.min_history].copy()
    inter["split"] = np.where(inter["rank_from_end"] == 0, "test",
                              np.where(inter["rank_from_end"] == 1, "valid", "train"))
    inter = inter.drop(columns=["rank_from_end"])
    print(f"after min_history>={a.min_history}: {len(inter):,} rows, "
          f"{inter.user_id.nunique():,} users | split "
          f"{inter.split.value_counts().to_dict()}", flush=True)

    counts = inter["item_id"].value_counts()
    have = set(meta["item_id"])
    pool_ids = [i for i in counts.index.astype(str) if i in have][:a.pool_size]
    pool = meta[meta["item_id"].isin(set(pool_ids))].reset_index(drop=True)
    cov = inter["item_id"].isin(set(pool_ids)).mean()
    print(f"pool {len(pool):,} | covers {cov:.1%} of interactions", flush=True)

    p = a.prefix
    inter[["user_id", "item_id", "rating", "timestamp", "dt", "split"]].to_parquet(
        out / f"{p}_interactions.parquet", index=False)
    meta.to_parquet(out / f"{p}_item_meta.parquet", index=False)
    pool.to_parquet(out / f"{p}_item_pool.parquet", index=False)
    doclen = pool.apply(lambda r: len(f"{r.category_path}{r.brand}{r.title}"
                                      f"{r.features}{r.description}"), axis=1).mean()
    stats = {"dataset": "Steam (SASRec benchmark)", "prefix": p,
             "split": "leave-one-out by time (no official split ships with Steam)",
             "cat_fine_source": "tags[0]", "brand_source": "publisher else developer",
             "interactions": len(inter), "users": int(inter.user_id.nunique()),
             "items_interacted": int(inter.item_id.nunique()),
             "items_with_metadata": len(meta), "pool": len(pool),
             "interaction_coverage_of_pool": float(cov),
             "mean_document_chars": float(doclen),
             "note": "no product description field; documents are ~1/7 the length of Beauty's"}
    (out / f"{p}_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
