"""Prepare MIND impression-level Rec-R1-style GRPO data.

Policy input: recent clicked news history only.
Hidden reward data: current impression candidate pool and clicked target(s).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mind_impression_prompt import build_messages  # noqa: E402
from sft_common import load_config, load_entity_labels, load_news_lookups, parse_history, parse_impressions, ppath  # noqa: E402


def clean_text(value: Any, max_chars: int = 160) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0]


def render_history(
    news_ids: list[str],
    *,
    title_of: dict[str, str],
    cat_of: dict[str, str],
    sub_of: dict[str, str],
    entity_of: dict[str, list[str]],
    cap: int,
    max_entities: int,
) -> str:
    rows = []
    for i, nid in enumerate(list(news_ids or [])[-cap:], start=1):
        title = clean_text(title_of.get(nid, ""))
        if not title:
            continue
        cat = clean_text(cat_of.get(nid, ""))
        sub = clean_text(sub_of.get(nid, ""))
        ents = [clean_text(x, 60) for x in entity_of.get(nid, [])[:max_entities] if clean_text(x, 60)]
        meta = "/".join(x for x in (cat, sub) if x) or "news"
        ent_text = f" | entities: {', '.join(ents)}" if ents else ""
        rows.append(f"{i}. [{meta}] {title}{ent_text}")
    return "\n".join(rows) if rows else "none"


def build_entity_lookup(news_meta: pd.DataFrame, entity_labels: dict[str, str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in news_meta[["news_id", "entity_ids"]].itertuples(index=False):
        vals = []
        entity_ids = r.entity_ids
        if hasattr(entity_ids, "tolist"):
            entity_ids = entity_ids.tolist()
        if isinstance(entity_ids, (list, tuple)):
            for eid in entity_ids:
                label = entity_labels.get(eid, eid)
                if label:
                    vals.append(str(label))
        out[str(r.news_id)] = vals
    return out


def user_split(users: list[str], seed: int, val_frac: float, test_frac: float) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    arr = np.array(sorted(users))
    rng.shuffle(arr)
    n_val = max(1, int(len(arr) * val_frac))
    n_test = max(1, int(len(arr) * test_frac))
    val = set(arr[:n_val])
    test = set(arr[n_val:n_val + n_test])
    return {u: ("val" if u in val else "test" if u in test else "train") for u in arr}


def build_rows(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    cfg = load_config()
    news_meta = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"]))
    behaviors = pd.read_parquet(ppath(cfg["paths"]["behaviors_parquet"]))
    lookups = load_news_lookups(news_meta)
    title_of = lookups["title_of"]
    cat_of = lookups["cat_of"]
    sub_of = lookups["sub_of"]
    known_news = set(news_meta.news_id.astype(str).tolist())
    entity_of = build_entity_lookup(news_meta, load_entity_labels(cfg))

    split_of = user_split(
        behaviors.user_id.astype(str).drop_duplicates().tolist(),
        seed=int(args.seed),
        val_frac=float(args.val_user_frac),
        test_frac=float(args.test_user_frac),
    )

    rows = {"train": [], "val": [], "test": []}
    skipped_no_target = 0
    skipped_small_pool = 0
    for r in behaviors.sort_values(["user_id", "time", "impression_id"]).itertuples(index=False):
        imp = parse_impressions(r.impressions)
        candidates = [nid for nid, _ in imp if nid in known_news]
        targets = [nid for nid, label in imp if label == 1 and nid in known_news]
        if not targets:
            skipped_no_target += 1
            continue
        if len(candidates) < args.min_pool_size:
            skipped_small_pool += 1
            continue
        hist = [nid for nid in parse_history(r.history) if nid in known_news]
        history_text = render_history(
            hist,
            title_of=title_of,
            cat_of=cat_of,
            sub_of=sub_of,
            entity_of=entity_of,
            cap=int(args.history_cap),
            max_entities=int(args.max_entities_per_item),
        )
        gt = {
            "impression_id": int(r.impression_id),
            "user_id": str(r.user_id),
            "target_items": targets,
            "candidate_items": candidates,
        }
        split = split_of[str(r.user_id)]
        rows[split].append({
            "data_source": "mind_impression_rl",
            "prompt": build_messages(recent_click_history=history_text),
            "ability": "news_impression_retrieval",
            "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
            "extra_info": {
                "split": split,
                "impression_id": int(r.impression_id),
                "user_id": str(r.user_id),
                "n_history": len(hist),
                "n_candidates": len(candidates),
                "n_targets": len(targets),
            },
        })

    if args.max_train_rows:
        rows["train"] = rows["train"][: int(args.max_train_rows)]
    if args.max_val_rows:
        rows["val"] = rows["val"][: int(args.max_val_rows)]
    if args.max_test_rows:
        rows["test"] = rows["test"][: int(args.max_test_rows)]
    stats = {
        "train": len(rows["train"]),
        "val": len(rows["val"]),
        "test": len(rows["test"]),
        "skipped_no_target": skipped_no_target,
        "skipped_small_pool": skipped_small_pool,
        "history_cap": int(args.history_cap),
        "min_pool_size": int(args.min_pool_size),
    }
    rows["_stats"] = [stats]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/processed/mind_impression_grpo_history")
    ap.add_argument("--history_cap", type=int, default=20)
    ap.add_argument("--max_entities_per_item", type=int, default=4)
    ap.add_argument("--min_pool_size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_user_frac", type=float, default=0.05)
    ap.add_argument("--test_user_frac", type=float, default=0.10)
    ap.add_argument("--max_train_rows", type=int, default=0)
    ap.add_argument("--max_val_rows", type=int, default=0)
    ap.add_argument("--max_test_rows", type=int, default=0)
    args = ap.parse_args()

    out_dir = ppath(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(args)
    stats = rows.pop("_stats")[0]
    for split, split_rows in rows.items():
        path = out_dir / f"{split}.parquet"
        pd.DataFrame(split_rows).to_parquet(path, index=False)
        print(f"{split}: {len(split_rows):,} rows -> {path}")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

