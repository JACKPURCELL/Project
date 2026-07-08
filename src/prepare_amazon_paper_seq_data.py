"""Prepare a Rec-R1-like Amazon Beauty sequential recommendation split.

This creates chronological sequential examples:
latest purchase history titles -> one query -> global BM25 item-pool ranking
against the next positive item.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amazon_paper_seq_prompt import build_messages  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ppath(rel: str) -> Path:
    return PROJECT_ROOT / rel


def clean_title(value: Any, max_chars: int) -> str:
    title = " ".join(str(value or "").split())
    if len(title) <= max_chars:
        return title
    return title[:max_chars].rsplit(" ", 1)[0]


def render_history(item_ids: list[str], title_of: dict[str, str], max_chars: int) -> str:
    rows = []
    for i, item_id in enumerate(item_ids, start=1):
        title = clean_title(title_of.get(item_id, ""), max_chars=max_chars)
        if title:
            rows.append(f"{i}. {title}")
    return "\n".join(rows) if rows else "none"


def load_positive_interactions() -> pd.DataFrame:
    pos_path = ppath("data/processed/amazon_v2/amazon_v2_positive_interactions.parquet")
    if not pos_path.exists():
        raise FileNotFoundError(f"{pos_path} does not exist; run src/build_amazon_v2_dataset.py first")
    return pd.read_parquet(pos_path, columns=["user_id", "item_id", "rating", "timestamp", "split"])


def load_item_docs(pool_items: set[str], *, index_text: str) -> pd.DataFrame:
    docs = pd.read_parquet(
        ppath("data/processed/amazon_v2/amazon_v2_item_docs.parquet"),
        columns=["item_id", "title", "brand", "cat_fine", "doc_text"],
    )
    docs = docs.dropna(subset=["item_id", "title"]).drop_duplicates("item_id")
    docs["item_id"] = docs["item_id"].astype(str)
    docs["title"] = docs["title"].fillna("").astype(str)
    docs = docs[docs["item_id"].isin(pool_items)].copy()
    if index_text == "title":
        docs["doc_text"] = docs["title"]
    elif index_text == "metadata":
        docs["doc_text"] = docs["doc_text"].fillna(docs["title"]).astype(str)
    else:
        raise ValueError(f"unsupported index_text={index_text!r}")
    return docs.reset_index(drop=True)


def build_examples(args: argparse.Namespace) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, Any]]:
    total_needed = args.train_size + args.val_size + args.test_size
    pos = load_positive_interactions()
    pos["user_id"] = pos["user_id"].astype(str)
    pos["item_id"] = pos["item_id"].astype(str)
    pos = pos[pos["rating"] >= args.positive_threshold].copy()

    item_counts = pos["item_id"].value_counts()
    pool_items = set(item_counts.head(args.item_pool_size).index.astype(str))
    item_docs = load_item_docs(pool_items, index_text=args.index_text)
    pool_items = set(item_docs["item_id"].astype(str))
    title_of = dict(zip(item_docs["item_id"].astype(str), item_docs["title"].astype(str)))

    pos = pos[pos["item_id"].isin(title_of)].sort_values(["timestamp", "user_id"], kind="mergesort")
    histories: dict[str, list[str]] = defaultdict(list)
    samples: deque[dict[str, Any]] = deque(maxlen=total_needed)

    for r in pos.itertuples(index=False):
        uid = str(r.user_id)
        item_id = str(r.item_id)
        hist = histories[uid]
        visible = [x for x in hist[-args.history_cap:] if x in title_of]
        if visible and item_id in pool_items:
            purchase_history = render_history(visible, title_of, args.max_title_chars)
            target_title = clean_title(title_of.get(item_id, ""), args.max_title_chars)
            gt = {
                "user_id": uid,
                "target_item": item_id,
                "target_title": target_title,
                "target_timestamp": int(r.timestamp),
            }
            samples.append({
                "data_source": "amazon_paper_seq_rl",
                "prompt": build_messages(purchase_history=purchase_history),
                "ability": "sequential_product_retrieval",
                "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
                "extra_info": {
                    "user_id": uid,
                    "target_item": item_id,
                    "target_title": target_title,
                    "target_timestamp": int(r.timestamp),
                    "history_cap": args.history_cap,
                    "item_pool_size": len(pool_items),
                },
            })
        hist.append(item_id)

    rows = list(samples)
    stats = {
        "positive_rows_after_filter": int(len(pos)),
        "item_pool_size": int(len(pool_items)),
        "examples_kept_latest_chronological": int(len(rows)),
        "train_size": int(min(args.train_size, len(rows))),
        "val_size": int(max(0, min(args.val_size, len(rows) - args.train_size))),
        "test_size": int(max(0, min(args.test_size, len(rows) - args.train_size - args.val_size))),
        "history_cap": int(args.history_cap),
        "positive_threshold": float(args.positive_threshold),
        "index_text": args.index_text,
    }
    return rows, item_docs, stats


def write_lucene_collection(item_docs: pd.DataFrame, out_dir: Path) -> None:
    collection_dir = out_dir / "lucene_collection"
    collection_dir.mkdir(parents=True, exist_ok=True)
    docs_path = collection_dir / "docs.jsonl"
    with docs_path.open("w") as f:
        for r in item_docs[["item_id", "doc_text"]].itertuples(index=False):
            f.write(json.dumps({"id": str(r.item_id), "contents": str(r.doc_text or "")}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/processed/amazon_paper_seq")
    ap.add_argument("--train_size", type=int, default=96778)
    ap.add_argument("--val_size", type=int, default=3538)
    ap.add_argument("--test_size", type=int, default=1538)
    ap.add_argument("--item_pool_size", type=int, default=43982)
    ap.add_argument("--history_cap", type=int, default=10)
    ap.add_argument("--max_title_chars", type=int, default=128)
    ap.add_argument("--positive_threshold", type=float, default=4.0)
    ap.add_argument("--index_text", choices=["title", "metadata"], default="metadata")
    args = ap.parse_args()

    out_dir = ppath(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, item_docs, stats = build_examples(args)
    if len(rows) < args.train_size + args.val_size + args.test_size:
        print(f"warning: only built {len(rows):,} examples")

    train_end = min(args.train_size, len(rows))
    val_end = min(train_end + args.val_size, len(rows))
    splits = {
        "train": rows[:train_end],
        "val": rows[train_end:val_end],
        "test": rows[val_end:val_end + args.test_size],
    }
    for split, split_rows in splits.items():
        path = out_dir / f"{split}.parquet"
        pd.DataFrame(split_rows).to_parquet(path, index=False)
        print(f"{split}: {len(split_rows):,} rows -> {path}")

    item_docs[["item_id", "title", "doc_text"]].to_parquet(out_dir / "item_pool.parquet", index=False)
    write_lucene_collection(item_docs[["item_id", "doc_text"]], out_dir)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
