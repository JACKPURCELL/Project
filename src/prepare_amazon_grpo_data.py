"""Prepare Amazon Beauty v2 direct-GRPO data.

Policy input contains only profile/session/trending context. Target item ids and
candidate pools are stored only in reward_model.ground_truth for the frozen scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amazon_direct_rl_prompt import AMAZON_SOURCES, build_joint_messages  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DAY_MS = 86_400_000


def ppath(rel: str) -> Path:
    return PROJECT_ROOT / rel


def listify(x: Any) -> list:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, list):
        return x
    return []


def item_line(item: dict[str, Any]) -> str:
    cat = item.get("cat") or "unknown"
    brand = item.get("brand") or "unknown brand"
    title = item.get("title") or "unknown product"
    return f"- [{cat}] {brand} | {title}"


def render_items(items: list[dict[str, Any]], cap: int) -> str:
    rows = [item_line(x) for x in listify(items)[-cap:]]
    return "\n".join(rows) if rows else "none"


def stable_rng(*parts: str) -> np.random.Generator:
    h = hashlib.blake2b("||".join(parts).encode("utf-8"), digest_size=8).digest()
    seed = int.from_bytes(h, byteorder="little", signed=False)
    return np.random.default_rng(seed)


def sample_without(items: list[str], *, avoid: set[str], n: int, rng: np.random.Generator) -> list[str]:
    if n <= 0 or not items:
        return []
    if len(items) <= n + len(avoid):
        return [x for x in items if x not in avoid][:n]
    out: list[str] = []
    seen = set(avoid)
    # Rejection sampling is much cheaper than scanning the full 207k-item corpus
    # for every row. Pool sizes are small, so this converges quickly.
    max_attempts = max(1000, n * 20)
    for _ in range(max_attempts):
        item = items[int(rng.integers(0, len(items)))]
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
        if len(out) >= n:
            return out
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
            if len(out) >= n:
                break
    return out


def build_pool(
    *,
    target: str,
    target_cat: str,
    cat_to_items: dict[str, list[str]],
    all_items: list[str],
    user_id: str,
    pool_size: int,
    same_cat_size: int,
) -> list[str]:
    rng = stable_rng(user_id, target)
    pool = [target]
    avoid = {target}
    same = sample_without(
        cat_to_items.get(target_cat, []),
        avoid=avoid,
        n=max(0, same_cat_size),
        rng=rng,
    )
    pool.extend(same)
    avoid.update(same)
    rest = sample_without(
        all_items,
        avoid=avoid,
        n=max(0, pool_size - len(pool)),
        rng=rng,
    )
    pool.extend(rest)
    rng.shuffle(pool)
    if target not in pool:
        pool[0] = target
    return pool[:pool_size]


def build_trending_contexts(pos: pd.DataFrame, docs: pd.DataFrame, days: np.ndarray, window_days: int) -> dict[str, str]:
    """Render previous-window top categories per target day, without same-day future info."""
    meta = docs[["item_id", "cat_fine"]].drop_duplicates("item_id")
    x = pos[["item_id", "dt"]].merge(meta, on="item_id", how="left")
    x = x.dropna(subset=["cat_fine"]).copy()
    x["day"] = x["dt"].dt.normalize()
    daily_cat = x.groupby(["day", "cat_fine"], sort=False).size().rename("cnt")
    pivot = daily_cat.unstack(fill_value=0).sort_index()
    if pivot.empty:
        return {str(day): "none" for day in np.unique(days)}
    full_index = pd.date_range(pivot.index.min(), max(pivot.index.max(), pd.Timestamp(max(days))), freq="D")
    pivot = pivot.reindex(full_index, fill_value=0)
    prev_window = pivot.shift(1, fill_value=0).rolling(window=window_days, min_periods=1).sum()
    out: dict[str, str] = {}
    for day in np.unique(days):
        ts = pd.Timestamp(day)
        if ts not in prev_window.index:
            out[str(day)] = "none"
            continue
        row = prev_window.loc[ts]
        top = row[row > 0].sort_values(ascending=False).head(12)
        out[str(day)] = (
            "Top previous-week categories: "
            + ", ".join(f"{cat} ({int(cnt)})" for cat, cnt in top.items())
            if len(top)
            else "none"
        )
    return out


def build_rows(
    split: str,
    *,
    max_rows: int,
    balance_train: bool,
    e_only_ratio: float,
    seed: int,
    pool_size: int,
    same_cat_size: int,
    profile_cap: int,
    session_cap: int,
    trending_window_days: int,
) -> list[dict[str, Any]]:
    base = ppath("data/processed/amazon_v2")
    ds_path = base / f"amazon_v2_{split}.parquet"
    if not ds_path.exists():
        raise FileNotFoundError(f"{ds_path} does not exist; run src/build_amazon_v2_dataset.py first")
    df = pd.read_parquet(ds_path)
    if split == "train" and balance_train and not max_rows:
        df = balance_train_rows(df, e_only_ratio=e_only_ratio, seed=seed)
    if max_rows:
        df = df.head(max_rows).copy()
    docs = pd.read_parquet(base / "amazon_v2_item_docs.parquet", columns=["item_id", "title", "brand", "cat_fine", "doc_text"])
    docs = docs.dropna(subset=["item_id", "doc_text"]).drop_duplicates("item_id")
    all_items = docs["item_id"].astype(str).tolist()
    cat_to_items = {
        str(cat): g["item_id"].astype(str).tolist()
        for cat, g in docs.groupby("cat_fine", sort=False)
        if pd.notna(cat)
    }
    pos = pd.read_parquet(base / "amazon_v2_positive_interactions.parquet", columns=["item_id", "dt"])
    days = df["target_dt"].dt.normalize().values.astype("datetime64[ns]")
    trend_ctx = build_trending_contexts(pos, docs, days, trending_window_days)

    out = []
    for idx, r in enumerate(df.itertuples(index=False)):
        target = str(r.target_item)
        target_cat = str(r.target_cat)
        source_targets = {
            "personalized": [target] if bool(r.is_personalized) else [],
            "exploratory": [target] if bool(r.is_exploratory) else [],
            "trending": [target] if bool(r.is_trending) else [],
        }
        if not any(source_targets.values()):
            continue
        pool = build_pool(
            target=target,
            target_cat=target_cat,
            cat_to_items=cat_to_items,
            all_items=all_items,
            user_id=str(r.user_id),
            pool_size=pool_size,
            same_cat_size=same_cat_size,
        )
        day = str(np.datetime64(pd.Timestamp(r.target_dt).normalize(), "ns"))
        messages = build_joint_messages(
            user_profile=render_items(listify(r.profile), profile_cap),
            current_session=render_items(listify(r.session), session_cap),
            trending_context=trend_ctx.get(day, "none"),
        )
        gt = {
            "user_id": str(r.user_id),
            "target_item": target,
            "source_targets": source_targets,
            "pool_by_target": {target: pool},
        }
        out.append({
            "data_source": "amazon_direct_rl",
            "prompt": messages,
            "ability": "product_retrieval",
            "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
            "extra_info": {
                "split": split,
                "index": idx,
                "user_id": str(r.user_id),
                "target_cat": target_cat,
                "n_applicable_sources": int(sum(bool(source_targets[s]) for s in AMAZON_SOURCES)),
                "pool_size": len(pool),
            },
        })
    return out


def balance_train_rows(df: pd.DataFrame, *, e_only_ratio: float, seed: int) -> pd.DataFrame:
    """Reduce Amazon's Exploratory-only dominance for RL training.

    Validation/test stay natural. Training keeps every row with P or T supervision and
    samples pure E rows to a configurable ratio against that anchor set.
    """
    has_p = df["is_personalized"].astype(bool)
    has_t = df["is_trending"].astype(bool)
    has_e = df["is_exploratory"].astype(bool)
    anchor = df[has_p | has_t].copy()
    e_only = df[has_e & ~(has_p | has_t)].copy()
    n_e = min(len(e_only), int(round(max(1, len(anchor)) * e_only_ratio)))
    if n_e > 0:
        e_keep = e_only.sample(n=n_e, random_state=seed)
        out = pd.concat([anchor, e_keep], ignore_index=True)
    else:
        out = anchor
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--out_dir", default="data/processed/amazon_grpo")
    ap.add_argument("--balance_train", action="store_true")
    ap.add_argument("--e_only_ratio", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool_size", type=int, default=200)
    ap.add_argument("--same_cat_size", type=int, default=100)
    ap.add_argument("--profile_cap", type=int, default=20)
    ap.add_argument("--session_cap", type=int, default=5)
    ap.add_argument("--trending_window_days", type=int, default=7)
    args = ap.parse_args()

    out_dir = ppath(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        rows = build_rows(
            split,
            max_rows=args.max_rows,
            balance_train=args.balance_train,
            e_only_ratio=args.e_only_ratio,
            seed=args.seed,
            pool_size=args.pool_size,
            same_cat_size=args.same_cat_size,
            profile_cap=args.profile_cap,
            session_cap=args.session_cap,
            trending_window_days=args.trending_window_days,
        )
        path = out_dir / f"{split}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        print(f"{split}: {len(rows):,} rows -> {path}")


if __name__ == "__main__":
    main()
