"""Yelp in the same artefact shape as the Amazon categories and Steam.

Yelp is the first dataset here where the intent set genuinely has to change rather than transfer,
and that is the reason to run it. Three of the four Amazon intents carry over unchanged
(`personalized`, `complementary`, `trending` all key on the item's fine category, which maps to a
business category). The fourth does not: **Yelp has no brand**. Chain name covers only a small
share of businesses, and revisiting the same business is repeat consumption, not brand loyalty —
and it is such a strong signal on Yelp that a lane built on it would inflate the whole table.

So `brand_loyalty` is replaced by `locality`: is the target business inside the area this user
normally goes to? That is a dimension Amazon has no analogue for, it is rule-checkable from
lat/long, and — the property that decides whether a lane is worth having — it lands on a *different
part of the business document* (address and city) than the three category lanes do. Our C1 result
says lanes whose optimal action coincides collapse into each other; lanes that must describe
different fields do not.

`occasion` (GoodForKids / RomanticAmbience / GoodForGroups from `attributes`) is the natural fifth
and lands on yet another field. It is emitted here as an optional lane so the coverage measurement
can decide whether it earns its place.

Documents are built to the same shape as `product_document`: the fields a searcher would match
against, in a fixed order, so the retriever sees Yelp the way it sees Amazon.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
YELP = ROOT / "data/yelp"

# Attribute -> the phrase a query would use. Only attributes that describe an *occasion* are kept;
# operational ones (BusinessAcceptsCreditCards, WheelchairAccessible) do not separate lanes.
OCCASION_ATTRS = {
    "GoodForKids": "good for kids",
    "RestaurantsGoodForGroups": "good for groups",
    "GoodForDancing": "good for dancing",
    "OutdoorSeating": "outdoor seating",
    "RestaurantsTakeOut": "takeout",
    "RestaurantsDelivery": "delivery",
    "DogsAllowed": "dogs allowed",
    "HappyHour": "happy hour",
    "BusinessAcceptsCreditCards": None,   # operational, deliberately excluded
}


def truthy(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().strip("'\"").lower() in ("true", "yes")
    return False


def parse_attrs(a) -> dict:
    if a is None or (isinstance(a, float) and math.isnan(a)):
        return {}
    if isinstance(a, dict):
        return a
    if isinstance(a, str):
        try:
            return ast.literal_eval(a)
        except Exception:  # noqa: BLE001
            return {}
    return {}


def business_document(r) -> str:
    """Same field-per-line shape as the Amazon product document."""
    parts = [("Category", r.get("categories") or ""),
             ("Name", r.get("name") or ""),
             ("City", f"{r.get('city') or ''}, {r.get('state') or ''}".strip(", ")),
             ("Rating", f"{r.get('stars')} stars from {r.get('review_count')} reviews"
                        if r.get("stars") is not None else "")]
    at = parse_attrs(r.get("attributes"))
    occ = [v for k, v in OCCASION_ATTRS.items() if v and truthy(at.get(k))]
    if occ:
        parts.append(("Features", ", ".join(occ)))
    price = str(at.get("RestaurantsPriceRange2", "")).strip("'\"")
    if price and price.isdigit():
        parts.append(("Price", "$" * int(price)))
    return "\n".join(f"{k}: {v}" for k, v in parts if v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--business", type=Path, default=YELP / "yelp_academic_dataset_business.json")
    ap.add_argument("--reviews", type=Path, default=YELP / "yelp_academic_dataset_review.json")
    ap.add_argument("--prefix", default="yl")
    ap.add_argument("--pool-size", type=int, default=43982, help="Beauty's pool size")
    ap.add_argument("--min-history", type=int, default=4)
    a = ap.parse_args()
    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)

    biz = []
    with a.business.open() as f:
        for line in f:
            try:
                biz.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue
    b = pd.DataFrame(biz)
    b["business_id"] = b["business_id"].astype(str)
    print(f"businesses {len(b):,} | columns {list(b.columns)}", flush=True)

    rows = []
    for r in b.to_dict("records"):
        cats = [c.strip() for c in str(r.get("categories") or "").split(",") if c.strip()]
        at = parse_attrs(r.get("attributes"))
        rows.append({
            "item_id": r["business_id"],
            "title": r.get("name") or "",
            # No brand on Yelp. Left empty on purpose: the brand_loyalty rule then never fires,
            # which is the documented reason that intent is replaced rather than faked.
            "brand": "",
            "categories": cats,
            "category_path": " > ".join(cats),
            "cat_top": cats[0] if cats else None,
            "cat_fine": cats[-1] if cats else None,
            "city": r.get("city") or "", "state": r.get("state") or "",
            "latitude": r.get("latitude"), "longitude": r.get("longitude"),
            "stars": r.get("stars"), "review_count": r.get("review_count"),
            "occasion": [v for k, v in OCCASION_ATTRS.items() if v and truthy(at.get(k))],
            "price": str(at.get("RestaurantsPriceRange2", "")).strip("'\""),
            "doc_text": business_document(r),
        })
    meta = pd.DataFrame(rows)

    inter = []
    with a.reviews.open() as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            inter.append((d.get("user_id"), str(d.get("business_id")),
                          d.get("stars"), d.get("date")))
    i = pd.DataFrame(inter, columns=["user_id", "item_id", "rating", "dt"])
    i = i.dropna(subset=["user_id", "item_id", "dt"])
    i["dt"] = pd.to_datetime(i["dt"], errors="coerce")
    i = i.dropna(subset=["dt"])
    i["timestamp"] = i["dt"].astype("int64") // 10**6
    i["rating"] = i["rating"].astype("float32")
    print(f"reviews {len(i):,} | users {i.user_id.nunique():,} | "
          f"businesses {i.item_id.nunique():,}", flush=True)

    # Leave-one-out by time, the protocol Steam uses here and the one SASRec introduced.
    i = i.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    i["from_end"] = i.groupby("user_id").cumcount(ascending=False)
    i = i[i.groupby("user_id")["item_id"].transform("size") >= a.min_history].copy()
    i["split"] = np.where(i["from_end"] == 0, "test",
                          np.where(i["from_end"] == 1, "valid", "train"))
    i = i.drop(columns=["from_end"])
    print(f"after min_history>={a.min_history}: {len(i):,} rows, {i.user_id.nunique():,} users | "
          f"{i.split.value_counts().to_dict()}", flush=True)

    counts = i["item_id"].value_counts()
    have = set(meta["item_id"])
    pool_ids = [x for x in counts.index.astype(str) if x in have][:a.pool_size]
    pool = meta[meta["item_id"].isin(set(pool_ids))].reset_index(drop=True)
    cov = i["item_id"].isin(set(pool_ids)).mean()
    print(f"pool {len(pool):,} | covers {cov:.1%} of reviews", flush=True)

    p = a.prefix
    i[["user_id", "item_id", "rating", "timestamp", "dt", "split"]].to_parquet(
        out / f"{p}_interactions.parquet", index=False)
    meta.to_parquet(out / f"{p}_item_meta.parquet", index=False)
    pool.to_parquet(out / f"{p}_item_pool.parquet", index=False)
    stats = {"dataset": "Yelp Open Dataset", "prefix": p,
             "split": "leave-one-out by time (Yelp ships no split)",
             "cat_fine_source": "categories[-1]", "brand": "absent — brand_loyalty replaced",
             "interactions": len(i), "users": int(i.user_id.nunique()),
             "items_interacted": int(i.item_id.nunique()),
             "items_with_metadata": len(meta), "pool": len(pool),
             "interaction_coverage_of_pool": float(cov),
             "mean_document_chars": float(pool["doc_text"].str.len().mean()),
             "pool_with_occasion": float((pool["occasion"].str.len() > 0).mean()),
             "pool_with_price": float((pool["price"] != "").mean()),
             "pool_with_latlong": float(pool["latitude"].notna().mean())}
    (out / f"{p}_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
