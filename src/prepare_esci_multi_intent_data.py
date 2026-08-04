"""Build ESCI multi-intent GRPO rows (full-catalog retrieval, human-labelled intents).

One row per (search query, intent) where `intent` in {exact, substitute, complement} and the
positives are the products a human annotator gave that relation for that query. We keep only
queries that carry all three relations, so the three intents are compared on exactly the same
queries — the decomposition claim is then not confounded by which queries each intent sees.

Splits follow ESCI's own train/test query partition (verified overlap = 1 query); we carve a
validation set out of train queries so the test queries stay untouched.

With --single, emits ONE row per query instead (intent="single", positives = the union of the three
relations) for the H1 single-vs-decomposed ablation.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from esci_multi_intent_prompt import build_messages, build_single_multi_messages  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LABEL_TO_INTENT = {"Exact": "exact", "Substitute": "substitute", "Complement": "complement"}
INTENTS = ("exact", "substitute", "complement")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=ROOT / "data/processed/esci_esc_rows.parquet")
    ap.add_argument("--pool", type=Path,
                    default=ROOT / "data/processed/esci_qwen3_embedding_4b/item_ids.npy")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "data/processed/esci_multi_intent")
    ap.add_argument("--val_queries", type=int, default=600, help="validation queries held out of train")
    ap.add_argument("--min_positives", type=int, default=1)
    ap.add_argument("--max_positives", type=int, default=32,
                    help="cap positives per (query,intent) to bound reward cost")
    ap.add_argument("--single", action="store_true", help="single-query ablation rows")
    ap.add_argument("--seed", type=int, default=20260727)
    args = ap.parse_args()

    data = pd.read_parquet(args.rows)
    # Accepts either the embedding cache's item_ids.npy or the item-meta parquet (same product set),
    # so the prep can run while the embedding precompute is still going.
    if args.pool.suffix == ".parquet":
        pool = set(pd.read_parquet(args.pool, columns=["product_id"])["product_id"].astype(str))
    else:
        pool = set(str(x) for x in np.load(args.pool, allow_pickle=False).tolist())
    print(f"rows {len(data):,}  catalog {len(pool):,}", flush=True)

    data = data[data["esci_label"].isin(LABEL_TO_INTENT)].copy()
    data["intent"] = data["esci_label"].map(LABEL_TO_INTENT)
    data["product_id"] = data["product_id"].astype(str)
    before = len(data)
    data = data[data["product_id"].isin(pool)]
    print(f"kept {len(data):,}/{before:,} judged rows whose product is embedded", flush=True)

    rng = np.random.default_rng(args.seed)
    # Validation queries are drawn from the TRAIN partition so ESCI's test queries stay unseen.
    train_queries = np.asarray(sorted(data.loc[data.split == "train", "query_id"].unique()))
    val_pick = set(rng.choice(train_queries, size=min(args.val_queries, len(train_queries)),
                              replace=False).tolist())

    def split_of(query_id, esci_split):
        if esci_split == "test":
            return "test"
        return "valid" if query_id in val_pick else "train"

    rows: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    counts: Counter = Counter()
    dropped_incomplete = 0

    for (query_id, query, esci_split), group in data.groupby(
        ["query_id", "query", "split"], sort=False
    ):
        by_intent = {
            intent: sorted(sub["product_id"].tolist())
            for intent, sub in group.groupby("intent", sort=False)
        }
        by_intent = {k: v for k, v in by_intent.items() if len(v) >= args.min_positives}
        if len(by_intent) < len(INTENTS):
            dropped_incomplete += 1
            continue
        split = split_of(query_id, esci_split)

        def capped(ids: list[str]) -> list[str]:
            if len(ids) <= args.max_positives:
                return ids
            idx = rng.choice(len(ids), size=args.max_positives, replace=False)
            return [ids[i] for i in sorted(idx)]

        if args.single:
            union = sorted({p for ids in by_intent.values() for p in ids})
            gt = {"query_id": str(query_id), "query": str(query), "intent": "single",
                  "positives": capped(union),
                  "n_by_intent": {k: len(v) for k, v in by_intent.items()}}
            rows[split].append({
                "data_source": "esci_single_query",
                "prompt": build_single_multi_messages(query=str(query)),
                "ability": "esci_retrieval",
                "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
                "extra_info": {"split": split, "query_id": str(query_id), "intent": "single",
                               "n_positives": len(gt["positives"])},
            })
            counts[(split, "single")] += 1
            continue

        for intent in INTENTS:
            positives = capped(by_intent[intent])
            gt = {"query_id": str(query_id), "query": str(query), "intent": intent,
                  "positives": positives,
                  "n_judged": {k: len(v) for k, v in by_intent.items()}}
            rows[split].append({
                "data_source": "esci_multi_intent",
                "prompt": build_messages(intent=intent, query=str(query)),
                "ability": "esci_retrieval",
                "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
                "extra_info": {"split": split, "query_id": str(query_id), "intent": intent,
                               "n_positives": len(positives)},
            })
            counts[(split, intent)] += 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        for shard, start in enumerate(range(0, max(len(split_rows), 1), 20000)):
            chunk = split_rows[start:start + 20000]
            if not chunk and shard:
                break
            pd.DataFrame(chunk).to_parquet(args.out_dir / f"{split}-{shard:05d}.parquet", index=False)
        print(f"{split}: {len(split_rows)} rows", flush=True)

    stats = {
        "mode": "single" if args.single else "multi_intent",
        "rows": {s: len(v) for s, v in rows.items()},
        "rows_by_intent": {f"{s}/{i}": int(counts[(s, i)]) for s in ("train", "valid", "test")
                           for i in (("single",) if args.single else INTENTS)},
        "dropped_queries_missing_an_intent": int(dropped_incomplete),
        "val_queries": len(val_pick),
        "max_positives": args.max_positives,
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
