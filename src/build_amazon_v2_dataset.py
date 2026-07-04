"""Build Amazon Beauty v2 data for query -> retriever RL.

This version is intentionally separate from the earlier feasibility table. It uses
positive-only targets/history, recomputes P/E labels from the visible profile, and
keeps metadata-rich item documents for lexical retrieval.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DAY_MS = 86_400_000


def load_config() -> dict[str, Any]:
    with open(PROJECT_ROOT / "config_amazon.yaml") as f:
        return yaml.safe_load(f)


def ppath(path: str) -> Path:
    return PROJECT_ROOT / path


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(as_text(x) for x in value if x)
    if isinstance(value, dict):
        return " ".join(f"{k}: {as_text(v)}" for k, v in value.items() if v)
    return str(value)


def load_interactions(cfg: dict[str, Any]) -> pd.DataFrame:
    frames = []
    for split, key in [("train", "train_csv"), ("valid", "valid_csv"), ("test", "test_csv")]:
        df = pd.read_csv(
            ppath(cfg["paths"][key]),
            dtype={"user_id": "string", "parent_asin": "string", "rating": "float32", "timestamp": "int64"},
        )
        df["split"] = split
        frames.append(df)
    inter = pd.concat(frames, ignore_index=True).rename(columns={"parent_asin": "item_id"})
    inter["_row"] = np.arange(len(inter), dtype=np.int64)
    inter["dt"] = pd.to_datetime(inter["timestamp"], unit="ms")
    return inter.sort_values(["user_id", "timestamp", "_row"], kind="mergesort").reset_index(drop=True)


def load_item_docs(cfg: dict[str, Any], needed_items: set[str]) -> pd.DataFrame:
    rows = []
    seen: set[str] = set()
    with open(ppath(cfg["paths"]["meta_jsonl"])) as f:
        for line in f:
            d = json.loads(line)
            item_id = d.get("parent_asin")
            if not item_id or item_id not in needed_items or item_id in seen:
                continue
            seen.add(item_id)
            cats = d.get("categories") or []
            title = d.get("title") or ""
            brand = d.get("store") or ""
            features = as_text(d.get("features"))
            description = as_text(d.get("description"))
            details = d.get("details") or {}
            detail_terms = " ".join(as_text(details.get(k)) for k in ("Color", "Material", "Hair Type", "Brand", "Product Benefits") if details.get(k))
            category_path = " > ".join(str(c) for c in cats if c)
            doc_text = " ".join(
                x for x in [category_path, brand, title, features, description, detail_terms] if x
            )
            rows.append({
                "item_id": item_id,
                "title": title,
                "brand": brand,
                "categories": cats,
                "category_path": category_path,
                "cat_top": cats[0] if cats else None,
                "cat_fine": cats[-1] if cats else None,
                "features": features,
                "description": description,
                "doc_text": doc_text,
                "price": coerce_float(d.get("price")),
                "rating_number": d.get("rating_number"),
                "average_rating": d.get("average_rating"),
            })
    return pd.DataFrame(rows)


def coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def compute_positive_targets(inter: pd.DataFrame, positive_threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    pos = inter[inter["rating"] >= positive_threshold].copy()
    target_idx = pos.groupby("user_id", sort=False).tail(1).index
    targets = pos.loc[target_idx, ["user_id", "item_id", "rating", "timestamp", "_row", "dt"]].copy()
    targets = targets.rename(columns={
        "item_id": "target_item",
        "rating": "target_rating",
        "timestamp": "target_timestamp",
        "_row": "target_row",
        "dt": "target_dt",
    })
    hist = pos.merge(targets[["user_id", "target_timestamp", "target_row", "target_dt"]], on="user_id", how="inner")
    before = (
        (hist["timestamp"] < hist["target_timestamp"])
        | ((hist["timestamp"] == hist["target_timestamp"]) & (hist["_row"] < hist["target_row"]))
    )
    hist = hist[before].copy()
    users_with_hist = set(hist["user_id"].unique())
    targets = targets[targets["user_id"].isin(users_with_hist)].reset_index(drop=True)
    hist = hist[hist["user_id"].isin(users_with_hist)].reset_index(drop=True)
    return targets, hist


def split_profile_session(hist: pd.DataFrame, last_k: int, within_days: float) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    hist["days_before"] = (hist["target_timestamp"] - hist["timestamp"]) / DAY_MS
    hist = hist.sort_values(["user_id", "timestamp", "_row"], kind="mergesort").copy()
    hist["rank_end"] = hist.groupby("user_id").cumcount(ascending=False)
    session_mask = (hist["rank_end"] < last_k) & (hist["days_before"] <= within_days)
    prof = hist[~session_mask].groupby("user_id", sort=False)["item_id"].apply(list).to_dict()
    sess = hist[session_mask].groupby("user_id", sort=False)["item_id"].apply(list).to_dict()
    return prof, sess


def exact_item_window_counts(pos: pd.DataFrame, targets: pd.DataFrame, window_days: int) -> np.ndarray:
    item_ts = {
        item: g["timestamp"].to_numpy(np.int64)
        for item, g in pos.sort_values("timestamp", kind="mergesort").groupby("item_id", sort=False)
    }
    win = np.int64(window_days * DAY_MS)
    counts = np.zeros(len(targets), dtype=np.int32)
    for i, (item, ts) in enumerate(zip(targets["target_item"].values, targets["target_timestamp"].values)):
        arr = item_ts.get(item)
        if arr is None:
            continue
        right = np.searchsorted(arr, ts, side="left")
        left = np.searchsorted(arr, ts - win, side="left")
        counts[i] = max(0, right - left)
    return counts


def daily_count_thresholds(pos: pd.DataFrame, target_days: np.ndarray, window_days: int, quantile: float) -> dict[np.datetime64, float]:
    events = pos.sort_values("timestamp", kind="mergesort")
    ev_ts = events["dt"].values.astype("datetime64[ns]")
    ev_item = events["item_id"].values
    win = np.timedelta64(window_days, "D")
    thresholds: dict[np.datetime64, float] = {}
    for day in np.unique(target_days):
        lo = np.searchsorted(ev_ts, day - win, side="left")
        hi = np.searchsorted(ev_ts, day, side="left")
        if hi <= lo:
            thresholds[day] = np.inf
            continue
        counts = pd.Series(ev_item[lo:hi]).value_counts().values
        thresholds[day] = float(np.quantile(counts, quantile)) if len(counts) else np.inf
    return thresholds


def fmt_items(item_ids: list[str], meta_by_item: dict[str, dict[str, Any]], cap: int | None = None) -> list[dict[str, Any]]:
    if cap is not None and len(item_ids) > cap:
        item_ids = item_ids[-cap:]
    out = []
    for item_id in item_ids:
        m = meta_by_item.get(item_id)
        if not m:
            continue
        out.append({
            "item": item_id,
            "title": m.get("title") or "",
            "cat": m.get("cat_fine"),
            "brand": m.get("brand") or "",
        })
    return out


def build_dataset(args: argparse.Namespace) -> None:
    cfg = load_config()
    out_dir = ppath("data/processed/amazon_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading interactions...")
    inter = load_interactions(cfg)
    if args.max_users:
        keep_users = set(inter["user_id"].drop_duplicates().head(args.max_users))
        inter = inter[inter["user_id"].isin(keep_users)].copy()
    print(f"  interactions: {len(inter):,}")
    pos = inter[inter["rating"] >= args.positive_threshold].copy()
    print(f"  positive interactions (rating>={args.positive_threshold:g}): {len(pos):,}")

    print("Loading metadata-rich item docs...")
    item_docs = load_item_docs(cfg, set(pos["item_id"].unique()))
    item_docs.to_parquet(out_dir / "amazon_v2_item_docs.parquet", index=False)
    meta_by_item = item_docs.set_index("item_id").to_dict("index")
    cat_of = item_docs.set_index("item_id")["cat_fine"].to_dict()
    print(f"  item docs: {len(item_docs):,}")

    print("Building last-positive targets and positive history...")
    targets, hist = compute_positive_targets(inter, args.positive_threshold)
    targets = targets[targets["target_item"].isin(meta_by_item)].copy()
    hist = hist[hist["item_id"].isin(meta_by_item)].copy()
    print(f"  targets with positive history: {len(targets):,}")
    print(f"  positive history rows: {len(hist):,}")

    print("Splitting visible profile/session...")
    prof_items, sess_items = split_profile_session(hist, args.session_last_k, args.session_within_days)

    print("Computing exact 7-day target-item counts and daily thresholds...")
    targets = targets.sort_values(["target_timestamp", "user_id"], kind="mergesort").reset_index(drop=True)
    target_days = targets["target_dt"].dt.normalize().values.astype("datetime64[ns]")
    cnt_7d = exact_item_window_counts(pos, targets, args.trending_window_days)
    thr_by_day = daily_count_thresholds(pos, target_days, args.trending_window_days, args.trending_quantile)
    thr = np.array([thr_by_day[d] for d in target_days], dtype=np.float32)
    is_trending = (cnt_7d > 0) & (cnt_7d >= thr)

    print("Assembling rows...")
    rows = []
    top_k = args.personalized_top_k
    for i, r in enumerate(targets.itertuples(index=False)):
        uid = str(r.user_id)
        target_item = str(r.target_item)
        target_meta = meta_by_item.get(target_item)
        if not target_meta:
            continue
        profile = fmt_items(prof_items.get(uid, []), meta_by_item, cap=args.profile_max_items)
        if not profile:
            continue
        session = fmt_items(sess_items.get(uid, []), meta_by_item)
        target_cat = target_meta.get("cat_fine")
        if not target_cat:
            continue
        profile_cats = [x["cat"] for x in profile if x.get("cat")]
        if not profile_cats:
            continue
        cnt = Counter(profile_cats)
        profile_cat_set = set(cnt)
        top_cats = {c for c, _ in cnt.most_common(top_k)}
        is_personalized = target_cat in top_cats
        is_exploratory = target_cat not in profile_cat_set
        rows.append({
            "user_id": uid,
            "target_item": target_item,
            "target_title": target_meta.get("title") or "",
            "target_cat": target_cat,
            "target_brand": target_meta.get("brand") or "",
            "target_rating": float(r.target_rating),
            "target_timestamp": int(r.target_timestamp),
            "target_dt": r.target_dt,
            "is_personalized": bool(is_personalized),
            "is_exploratory": bool(is_exploratory),
            "is_trending": bool(is_trending[i]),
            "cnt_7d": int(cnt_7d[i]),
            "trend_threshold_7d": float(thr[i]) if np.isfinite(thr[i]) else np.nan,
            "profile": profile,
            "session": session,
            "profile_len": len(profile),
            "session_len": len(session),
            "has_session": bool(session),
        })

    ds = pd.DataFrame(rows)
    ds.to_parquet(out_dir / "amazon_v2_dataset.parquet", index=False)
    write_splits(ds, out_dir, args.val_frac, args.test_frac, args.seed)
    pos[["user_id", "item_id", "rating", "timestamp", "dt", "split"]].to_parquet(
        out_dir / "amazon_v2_positive_interactions.parquet", index=False
    )
    write_stats(out_dir / "amazon_v2_stats.json", ds, item_docs, args)
    print_summary(ds, item_docs)
    print(f"\nSaved outputs under {out_dir}")


def write_splits(ds: pd.DataFrame, out_dir: Path, val_frac: float, test_frac: float, seed: int) -> None:
    if len(ds) == 0:
        for split in ["train", "val", "test"]:
            ds.to_parquet(out_dir / f"amazon_v2_{split}.parquet", index=False)
        return
    rng = np.random.default_rng(seed)
    idx = np.arange(len(ds))
    rng.shuffle(idx)
    n_val = int(round(len(ds) * val_frac))
    n_test = int(round(len(ds) * test_frac))
    val_idx = idx[:n_val]
    test_idx = idx[n_val:n_val + n_test]
    train_idx = idx[n_val + n_test:]
    ds.iloc[train_idx].sort_values("user_id").to_parquet(out_dir / "amazon_v2_train.parquet", index=False)
    ds.iloc[val_idx].sort_values("user_id").to_parquet(out_dir / "amazon_v2_val.parquet", index=False)
    ds.iloc[test_idx].sort_values("user_id").to_parquet(out_dir / "amazon_v2_test.parquet", index=False)


def write_stats(path: Path, ds: pd.DataFrame, item_docs: pd.DataFrame, args: argparse.Namespace) -> None:
    flags = ds[["is_personalized", "is_exploratory", "is_trending"]].sum(axis=1) if len(ds) else pd.Series(dtype=int)
    stats = {
        "rows": int(len(ds)),
        "items": int(item_docs["item_id"].nunique()),
        "positive_threshold": float(args.positive_threshold),
        "personalized": int(ds["is_personalized"].sum()) if len(ds) else 0,
        "exploratory": int(ds["is_exploratory"].sum()) if len(ds) else 0,
        "trending": int(ds["is_trending"].sum()) if len(ds) else 0,
        "at_least_one_source": int((flags >= 1).sum()) if len(ds) else 0,
        "at_least_two_sources": int((flags >= 2).sum()) if len(ds) else 0,
        "profile_len_mean": float(ds["profile_len"].mean()) if len(ds) else 0.0,
        "profile_len_median": float(ds["profile_len"].median()) if len(ds) else 0.0,
        "has_session_rate": float(ds["has_session"].mean()) if len(ds) else 0.0,
        "train_rows": int(round(len(ds) * (1.0 - args.val_frac - args.test_frac))),
        "val_rows": int(round(len(ds) * args.val_frac)),
        "test_rows": int(round(len(ds) * args.test_frac)),
    }
    path.write_text(json.dumps(stats, indent=2))


def print_summary(ds: pd.DataFrame, item_docs: pd.DataFrame) -> None:
    n = len(ds)
    print("\n" + "=" * 72)
    print("AMAZON BEAUTY V2 DATASET")
    print("=" * 72)
    print(f"rows: {n:,}")
    print(f"item docs: {item_docs['item_id'].nunique():,}")
    for col, label in [("is_personalized", "Personalized"), ("is_exploratory", "Exploratory"), ("is_trending", "Trending")]:
        count = int(ds[col].sum()) if n else 0
        print(f"{label:14s} {count:>10,}  ({count / n if n else 0:.1%})")
    flags = ds[["is_personalized", "is_exploratory", "is_trending"]].sum(axis=1) if n else pd.Series(dtype=int)
    print(f">=1 source     {int((flags >= 1).sum()):>10,}  ({(flags >= 1).mean() if n else 0:.1%})")
    print(f">=2 sources    {int((flags >= 2).sum()):>10,}  ({(flags >= 2).mean() if n else 0:.1%})")
    print(f"profile_len mean/median: {ds['profile_len'].mean() if n else 0:.2f} / {ds['profile_len'].median() if n else 0:.0f}")
    print(f"session non-empty: {int(ds['has_session'].sum()) if n else 0:,} ({ds['has_session'].mean() if n else 0:.1%})")
    print(f"target rating mean: {ds['target_rating'].mean() if n else 0:.3f}")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positive_threshold", type=float, default=4.0)
    ap.add_argument("--personalized_top_k", type=int, default=5)
    ap.add_argument("--session_last_k", type=int, default=3)
    ap.add_argument("--session_within_days", type=float, default=30.0)
    ap.add_argument("--profile_max_items", type=int, default=50)
    ap.add_argument("--trending_window_days", type=int, default=7)
    ap.add_argument("--trending_quantile", type=float, default=0.95)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--test_frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_users", type=int, default=0, help="debug only; keep first N users before processing")
    return ap.parse_args()


if __name__ == "__main__":
    build_dataset(parse_args())
