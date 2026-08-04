"""Single-query baseline data (ablation vs multi-intent v5).

ONE row per impression. Same context (history50/session/trending/zeitgeist/candidates) and
same reward as v5, but a generic no-intent prompt (build_single_messages). Target = union of
the impression's intent-matched clicks (A2: the SAME 83% supervision the multi-intent model
sees, so the only difference is 1 query vs 4).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mind_candidate_aware_intent_prompt import build_single_messages, build_single_multi_messages  # noqa: E402
from prepare_mind_semantic_grpo_data import build_entity_lookup, render_items, user_split  # noqa: E402
from prepare_mind_candidate_aware_grpo_data import _list, render_candidates  # noqa: E402
from sft_common import (  # noqa: E402
    SOURCES, load_config, load_entity_labels, load_news_lookups,
    parse_history, parse_impressions, ppath,
)


def build_rows(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    cfg = load_config()
    paths = cfg["paths"]
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"]))
    targets = pd.read_parquet(ppath(args.targets_path or "data/processed/targets_causal_zeitgeist.parquet"))
    trending = pd.read_parquet(ppath(args.trending_context_path or paths["trending_context_parquet"]))
    zeitgeist = pd.read_parquet(ppath(
        args.zeitgeist_context_path or "data/processed/zeitgeist_context_causal_hourly.parquet"))

    lookups = load_news_lookups(news_meta)
    title_of, abstract_of = lookups["title_of"], lookups["abstract_of"]
    cat_of, sub_of = lookups["cat_of"], lookups["sub_of"]
    known_news = set(news_meta.news_id.astype(str))
    entity_of = build_entity_lookup(news_meta, load_entity_labels(cfg))

    target_by_imp = {int(row.impression_id): row for row in targets.itertuples(index=False)}
    tr = trending[~trending["is_empty"]]
    trending_by_hour = dict(zip(pd.to_datetime(tr["hour_bucket"]), tr["context_text"]))
    zg = zeitgeist[~zeitgeist["is_empty"]]
    zbucket = "hour_bucket" if "hour_bucket" in zg.columns else "day_bucket"
    zeitgeist_by_bucket = dict(zip(pd.to_datetime(zg[zbucket]), zg["context_text"]))
    split_of = user_split(behaviors.user_id.astype(str).tolist(), seed=int(args.seed),
                          val_frac=float(args.val_user_frac), test_frac=float(args.test_user_frac))

    from mind_direct_rl_prompt import split_context
    from sft_common import join_contexts

    rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_counts: Counter[str] = Counter()
    skipped = 0
    pool_sizes, tgt_sizes = [], []
    for behavior in behaviors.sort_values(["user_id", "time", "impression_id"]).itertuples(index=False):
        impression_id = int(behavior.impression_id)
        target_row = target_by_imp.get(impression_id)
        if target_row is None:
            continue
        parsed = [(str(nid), int(label)) for nid, label in parse_impressions(behavior.impressions)
                  if str(nid) in known_news]
        candidates = [nid for nid, _ in parsed]
        if len(candidates) < int(args.min_pool_size):
            continue
        # A2 target: union of intent-matched clicks (same supervision as multi-intent)
        by_intent = {s: sorted(set(_list(getattr(target_row, f"{s}_target"))) & set(candidates)) for s in SOURCES}
        union_targets = sorted({t for s in SOURCES for t in by_intent[s]})
        if not union_targets:
            skipped += 1
            continue
        split = split_of[str(behavior.user_id)]
        cap = int(getattr(args, f"max_{split}_rows"))
        if cap and len(rows[split]) >= cap:
            continue
        history = [nid for nid in parse_history(behavior.history) if nid in known_news]
        sn = min(int(args.session_clicks), len(history))
        session_ids = history[-sn:] if sn else []
        long_term_ids = (history[:-sn] if sn else history)[-int(args.history_cap):]
        long_term_text = render_items(long_term_ids, title_of=title_of, abstract_of=abstract_of,
                                      cat_of=cat_of, sub_of=sub_of, entity_of=entity_of, cap=int(args.history_cap))
        session_text = render_items(session_ids, title_of=title_of, abstract_of=abstract_of,
                                    cat_of=cat_of, sub_of=sub_of, entity_of=entity_of, cap=int(args.session_clicks))
        candidate_text = render_candidates(candidates, title_of=title_of, abstract_of=abstract_of,
                                           cat_of=cat_of, sub_of=sub_of, entity_of=entity_of,
                                           seed=int(args.seed), impression_id=impression_id)
        anchor_time = pd.Timestamp(behavior.time)
        zkey = anchor_time.floor("h") if zbucket == "hour_bucket" else anchor_time.normalize()
        trending_text, zeitgeist_text = split_context(join_contexts(
            trending_by_hour.get(anchor_time.floor("h"), ""), zeitgeist_by_bucket.get(zkey, "")))
        pool_sizes.append(len(candidates)); tgt_sizes.append(len(union_targets))
        ground_truth = {
            "anchor_impression_id": impression_id, "impression_id": impression_id,
            "user_id": str(behavior.user_id), "intent": "single",
            "candidate_items": candidates, "target_items": union_targets,
        }
        builder = build_single_multi_messages if args.multi_intent_aware else build_single_messages
        rows[split].append({
            "data_source": "mind_single_query",
            "prompt": builder(
                long_term_history=long_term_text, current_session=session_text,
                trending_context=trending_text, zeitgeist_context=zeitgeist_text,
                candidate_news=candidate_text, template_version=args.template_version),
            "ability": "single_query_news_retrieval",
            "reward_model": {"style": "rule", "ground_truth": json.dumps(ground_truth)},
            "extra_info": {"split": split, "impression_id": impression_id, "anchor_impression_id": impression_id,
                           "user_id": str(behavior.user_id), "intent": "single",
                           "n_history": len(history), "n_candidates": len(candidates),
                           "n_targets": len(union_targets), "next_k": 1},
        })
        split_counts[split] += 1

    stats = {
        "split_rows": {s: len(v) for s, v in rows.items()},
        "skipped_no_labeled_target": int(skipped),
        "candidate_pool": {"mean": float(np.mean(pool_sizes)) if pool_sizes else 0.0,
                           "p50": float(np.percentile(pool_sizes, 50)) if pool_sizes else 0.0,
                           "p90": float(np.percentile(pool_sizes, 90)) if pool_sizes else 0.0,
                           "max": int(max(pool_sizes)) if pool_sizes else 0},
        "targets_per_row_mean": float(np.mean(tgt_sizes)) if tgt_sizes else 0.0,
        "history_cap": int(args.history_cap), "session_clicks": int(args.session_clicks),
        "target_definition": "A2 union of intent-matched clicks", "seed": int(args.seed),
        "targets_path": str(ppath(args.targets_path)),
    }
    rows["_stats"] = [stats]
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data/processed/mind_single_query_next1")
    p.add_argument("--history_cap", type=int, default=50)
    p.add_argument("--session_clicks", type=int, default=3)
    p.add_argument("--min_pool_size", type=int, default=2)
    p.add_argument("--targets_path", default="data/processed/targets_causal_zeitgeist_explore_session.parquet")
    p.add_argument("--trending_context_path", default="")
    p.add_argument("--zeitgeist_context_path", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_user_frac", type=float, default=0.05)
    p.add_argument("--test_user_frac", type=float, default=0.10)
    p.add_argument("--max_train_rows", type=int, default=0)
    p.add_argument("--max_val_rows", type=int, default=0)
    p.add_argument("--max_test_rows", type=int, default=0)
    p.add_argument("--rows_per_shard", type=int, default=10000)
    p.add_argument("--template_version", default="v2", choices=["v1", "v2"])
    p.add_argument("--multi_intent_aware", action="store_true",
                   help="use the multi-intent-aware single-query prompt (all intents folded into one paragraph)")
    args = p.parse_args()

    out_dir = ppath(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(args)
    stats = rows.pop("_stats")[0]
    for split, split_rows in rows.items():
        n = 0
        for shard_index, start in enumerate(range(0, len(split_rows), int(args.rows_per_shard))):
            path = out_dir / f"{split}-{shard_index:05d}.parquet"
            pd.DataFrame(split_rows[start:start + int(args.rows_per_shard)]).to_parquet(path, index=False, engine="pyarrow")
            n += 1
        print(f"{split}: {len(split_rows):,} rows -> {n} shards")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
