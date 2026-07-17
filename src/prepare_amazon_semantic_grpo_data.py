"""Build dense-retrieval Amazon rows while preserving the Rec-R1-aligned split."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import pandas as pd

from amazon_qwen_embedding import clean_text, truncate_text
from amazon_semantic_prompt import build_messages

ROOT = Path(__file__).resolve().parent.parent


def value_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return clean_text(value)


def render_history(item_ids: list[str], docs: dict[str, dict[str, Any]]) -> str:
    rows = []
    for position, item_id in enumerate(item_ids, start=1):
        row = docs[item_id]
        category = value_text(row.get("cat_fine")) or value_text(row.get("category_path"))
        title = truncate_text(row.get("title"), 180)
        brand = truncate_text(row.get("brand"), 60)
        features = truncate_text(row.get("features"), 220)
        parts = [f"{position}. [{category or 'Beauty & Personal Care'}] {title}"]
        if brand:
            parts.append(f"brand: {brand}")
        if features:
            parts.append(f"details: {features}")
        rows.append(" | ".join(parts))
    return "\n".join(rows) if rows else "none"


def old_targets(split_dir: Path) -> tuple[dict[str, list[str]], int]:
    result = {}
    timestamps = []
    for split in ("train", "val", "test"):
        frame = pd.read_parquet(split_dir / f"{split}.parquet", columns=["extra_info"])
        result[split] = [str(row["target_item"]) for row in frame["extra_info"]]
        timestamps.extend(int(row["target_timestamp"]) for row in frame["extra_info"])
    return result, min(timestamps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "data/processed/amazon_paper_seq_lucene_meta")
    parser.add_argument("--interactions", type=Path, default=ROOT / "data/processed/amazon_v2/amazon_v2_positive_interactions.parquet")
    parser.add_argument("--docs", type=Path, default=ROOT / "data/processed/amazon_v2/amazon_v2_item_docs.parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/amazon_semantic_grpo")
    parser.add_argument("--history-cap", type=int, default=10)
    parser.add_argument("--positive-threshold", type=float, default=4.0)
    args = parser.parse_args()

    expected, retained_from_timestamp = old_targets(args.source)
    sizes = {split: len(items) for split, items in expected.items()}
    total = sum(sizes.values())
    pool_ids = pd.read_parquet(args.source / "item_pool.parquet", columns=["item_id"])["item_id"].astype(str).tolist()
    pool = set(pool_ids)

    docs_frame = pd.read_parquet(
        args.docs,
        columns=["item_id", "title", "brand", "category_path", "cat_fine", "features"],
    ).drop_duplicates("item_id")
    docs_frame["item_id"] = docs_frame["item_id"].astype(str)
    docs_frame = docs_frame[docs_frame["item_id"].isin(pool)]
    docs = {str(row["item_id"]): row for row in docs_frame.to_dict("records")}
    missing = pool - set(docs)
    if missing:
        raise ValueError(f"missing metadata for {len(missing)} pool items")

    pos = pd.read_parquet(
        args.interactions, columns=["user_id", "item_id", "rating", "timestamp"]
    )
    pos["user_id"] = pos["user_id"].astype(str)
    pos["item_id"] = pos["item_id"].astype(str)
    pos = pos[(pos["rating"] >= args.positive_threshold) & pos["item_id"].isin(pool)]
    pos = pos.sort_values(["timestamp", "user_id"], kind="mergesort")

    histories: dict[str, list[str]] = defaultdict(list)
    samples: deque[dict[str, Any]] = deque(maxlen=total)
    for row in pos.itertuples(index=False):
        user_id = str(row.user_id)
        item_id = str(row.item_id)
        history = histories[user_id]
        visible = history[-args.history_cap:]
        if visible and int(row.timestamp) >= retained_from_timestamp:
            target_doc = docs[item_id]
            target_title = truncate_text(target_doc.get("title"), 180)
            ground_truth = {
                "user_id": user_id,
                "target_item": item_id,
                "target_title": target_title,
                "target_timestamp": int(row.timestamp),
                "item_pool_size": len(pool_ids),
            }
            samples.append({
                "data_source": "amazon_semantic_rl",
                "prompt": build_messages(purchase_history=render_history(visible, docs)),
                "ability": "sequential_product_semantic_retrieval",
                "reward_model": {"style": "rule", "ground_truth": json.dumps(ground_truth)},
                "extra_info": {
                    **ground_truth,
                    "history_cap": args.history_cap,
                    "reward_topk": 2000,
                },
            })
        history.append(item_id)

    rows = list(samples)
    if len(rows) != total:
        raise ValueError(f"expected {total:,} latest examples, got {len(rows):,}")
    train_end = sizes["train"]
    val_end = train_end + sizes["val"]
    split_rows = {
        "train": rows[:train_end],
        "val": rows[train_end:val_end],
        "test": rows[val_end:],
    }
    for split, current in split_rows.items():
        observed = [json.loads(row["reward_model"]["ground_truth"])["target_item"] for row in current]
        if observed != expected[split]:
            mismatch = next(i for i, (a, b) in enumerate(zip(observed, expected[split])) if a != b)
            raise ValueError(
                f"{split} no longer matches original split at row {mismatch}: "
                f"new={observed[mismatch]} old={expected[split][mismatch]}"
            )

    args.out.mkdir(parents=True, exist_ok=True)
    for split, current in split_rows.items():
        path = args.out / f"{split}.parquet"
        pd.DataFrame(current).to_parquet(path, index=False)
        print(f"{split}: {len(current):,} -> {path}", flush=True)
    stats = {
        "source_split": str(args.source),
        "train_size": sizes["train"],
        "val_size": sizes["val"],
        "test_size": sizes["test"],
        "item_pool_size": len(pool_ids),
        "history_cap": args.history_cap,
        "target": "single chronological next positive item",
        "split_target_ids_exact_match": True,
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
