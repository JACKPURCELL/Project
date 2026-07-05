"""Prepare Amazon Beauty sequential GRPO data.

This branch is Rec-R1-like: visible purchase history -> one retrieval query ->
frozen BM25 ranks a candidate item pool against the held-out next item.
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
from amazon_seq_prompt import build_messages  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent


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


def render_recent_history(profile: list[dict[str, Any]], session: list[dict[str, Any]], cap: int) -> str:
    items = listify(profile) + listify(session)
    rows = [item_line(x) for x in items[-cap:]]
    return "\n".join(rows) if rows else "none"


def stable_rng(*parts: str) -> np.random.Generator:
    h = hashlib.blake2b("||".join(parts).encode("utf-8"), digest_size=8).digest()
    seed = int.from_bytes(h, byteorder="little", signed=False)
    return np.random.default_rng(seed)


def sample_without(items: list[str], *, avoid: set[str], n: int, rng: np.random.Generator) -> list[str]:
    if n <= 0 or not items:
        return []
    out: list[str] = []
    seen = set(avoid)
    max_attempts = max(1000, n * 30)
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
            seen.add(item)
            out.append(item)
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
    rest = sample_without(all_items, avoid=avoid, n=max(0, pool_size - len(pool)), rng=rng)
    pool.extend(rest)
    rng.shuffle(pool)
    if target not in pool:
        pool[0] = target
    return pool[:pool_size]


def build_rows(
    split: str,
    *,
    max_rows: int,
    sample_rows: bool,
    seed: int,
    pool_size: int,
    same_cat_size: int,
    history_cap: int,
) -> list[dict[str, Any]]:
    base = ppath("data/processed/amazon_v2")
    ds_path = base / f"amazon_v2_{split}.parquet"
    if not ds_path.exists():
        raise FileNotFoundError(f"{ds_path} does not exist; run src/build_amazon_v2_dataset.py first")

    df = pd.read_parquet(ds_path)
    if max_rows and len(df) > max_rows:
        if sample_rows:
            df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
        else:
            df = df.head(max_rows).copy()

    docs = pd.read_parquet(base / "amazon_v2_item_docs.parquet", columns=["item_id", "cat_fine", "doc_text"])
    docs = docs.dropna(subset=["item_id", "doc_text"]).drop_duplicates("item_id")
    all_items = docs["item_id"].astype(str).tolist()
    cat_to_items = {
        str(cat): g["item_id"].astype(str).tolist()
        for cat, g in docs.groupby("cat_fine", sort=False)
        if pd.notna(cat)
    }

    out = []
    for idx, r in enumerate(df.itertuples(index=False)):
        target = str(r.target_item)
        target_cat = str(r.target_cat)
        pool = build_pool(
            target=target,
            target_cat=target_cat,
            cat_to_items=cat_to_items,
            all_items=all_items,
            user_id=str(r.user_id),
            pool_size=pool_size,
            same_cat_size=same_cat_size,
        )
        messages = build_messages(
            recent_history=render_recent_history(listify(r.profile), listify(r.session), history_cap)
        )
        gt = {
            "user_id": str(r.user_id),
            "target_item": target,
            "target_cat": target_cat,
            "pool": pool,
        }
        out.append({
            "data_source": "amazon_seq_rl",
            "prompt": messages,
            "ability": "sequential_product_retrieval",
            "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
            "extra_info": {
                "split": split,
                "index": idx,
                "user_id": str(r.user_id),
                "target_cat": target_cat,
                "pool_size": len(pool),
                "history_cap": history_cap,
            },
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    ap.add_argument("--max_train_rows", type=int, default=0)
    ap.add_argument("--max_val_rows", type=int, default=0)
    ap.add_argument("--max_test_rows", type=int, default=0)
    ap.add_argument("--out_dir", default="data/processed/amazon_seq_grpo")
    ap.add_argument("--sample_rows", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool_size", type=int, default=200)
    ap.add_argument("--same_cat_size", type=int, default=100)
    ap.add_argument("--history_cap", type=int, default=10)
    args = ap.parse_args()

    out_dir = ppath(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    max_by_split = {
        "train": args.max_train_rows,
        "val": args.max_val_rows,
        "test": args.max_test_rows,
    }
    for split in splits:
        rows = build_rows(
            split,
            max_rows=max_by_split[split],
            sample_rows=args.sample_rows,
            seed=args.seed,
            pool_size=args.pool_size,
            same_cat_size=args.same_cat_size,
            history_cap=args.history_cap,
        )
        path = out_dir / f"{split}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        print(f"{split}: {len(rows):,} rows -> {path}")


if __name__ == "__main__":
    main()
