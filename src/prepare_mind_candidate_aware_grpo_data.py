"""Build source-factorized candidate-aware MIND next-1 GRPO rows."""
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
from mind_candidate_aware_intent_prompt import build_messages  # noqa: E402
from mind_direct_rl_prompt import split_context  # noqa: E402
from prepare_mind_semantic_grpo_data import build_entity_lookup, render_items, user_split  # noqa: E402
from sft_common import (  # noqa: E402
    SOURCES,
    join_contexts,
    load_config,
    load_entity_labels,
    load_news_lookups,
    parse_history,
    parse_impressions,
    ppath,
)


def _list(value: Any) -> list[str]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple, set)):
        return []
    return [str(x) for x in value]


def _clean(value: Any, max_chars: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= int(max_chars):
        return text
    return text[: int(max_chars)].rsplit(" ", 1)[0]


def render_candidates(
    news_ids: list[str],
    *,
    title_of: dict[str, str],
    abstract_of: dict[str, str],
    cat_of: dict[str, str],
    sub_of: dict[str, str],
    entity_of: dict[str, list[str]],
    seed: int,
    impression_id: int,
) -> str:
    """Render every candidate while adapting optional detail to large pools."""
    ordered = list(dict.fromkeys(str(x) for x in news_ids))
    np.random.default_rng(int(seed) + int(impression_id)).shuffle(ordered)
    pool_size = len(ordered)
    abstract_chars = 120 if pool_size <= 60 else 40 if pool_size <= 120 else 0
    entity_cap = 2 if pool_size <= 60 else 1 if pool_size <= 120 else 0
    rows = []
    for index, nid in enumerate(ordered, start=1):
        title = _clean(title_of.get(nid, ""), 180)
        if not title:
            continue
        category = _clean(cat_of.get(nid, ""), 35)
        subcategory = _clean(sub_of.get(nid, ""), 50) if pool_size <= 120 else ""
        metadata = "/".join(x for x in (category, subcategory) if x) or "news"
        details = []
        if abstract_chars:
            abstract = _clean(abstract_of.get(nid, ""), abstract_chars)
            if abstract:
                details.append(abstract)
        entities = [_clean(x, 60) for x in entity_of.get(nid, [])[:entity_cap]]
        entities = [x for x in entities if x]
        if entities:
            details.append("entities: " + ", ".join(entities))
        suffix = " | " + " | ".join(details) if details else ""
        rows.append(f"{index}. [{metadata}] {title}{suffix}")
    return "\n".join(rows) if rows else "none"


def build_rows(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    cfg = load_config()
    paths = cfg["paths"]
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"]))
    targets = pd.read_parquet(ppath(args.targets_path or "data/processed/targets_causal_zeitgeist.parquet"))
    trending = pd.read_parquet(ppath(args.trending_context_path or paths["trending_context_parquet"]))
    zeitgeist = pd.read_parquet(ppath(
        args.zeitgeist_context_path or "data/processed/zeitgeist_context_causal_hourly.parquet"
    ))

    lookups = load_news_lookups(news_meta)
    title_of = lookups["title_of"]
    abstract_of = lookups["abstract_of"]
    cat_of = lookups["cat_of"]
    sub_of = lookups["sub_of"]
    known_news = set(news_meta.news_id.astype(str))
    entity_of = build_entity_lookup(news_meta, load_entity_labels(cfg))

    target_by_imp = {int(row.impression_id): row for row in targets.itertuples(index=False)}
    tr = trending[~trending["is_empty"]]
    trending_by_hour = dict(zip(pd.to_datetime(tr["hour_bucket"]), tr["context_text"]))
    zg = zeitgeist[~zeitgeist["is_empty"]]
    zeitgeist_bucket = "hour_bucket" if "hour_bucket" in zg.columns else "day_bucket"
    zeitgeist_by_bucket = dict(zip(pd.to_datetime(zg[zeitgeist_bucket]), zg["context_text"]))
    split_of = user_split(
        behaviors.user_id.astype(str).tolist(),
        seed=int(args.seed),
        val_frac=float(args.val_user_frac),
        test_frac=float(args.test_user_frac),
    )

    rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    source_counts: Counter[tuple[str, str]] = Counter()
    active_source_counts: Counter[int] = Counter()
    pool_sizes = []
    skipped_no_labeled_target = 0
    for behavior in behaviors.sort_values(["user_id", "time", "impression_id"]).itertuples(index=False):
        impression_id = int(behavior.impression_id)
        target_row = target_by_imp.get(impression_id)
        if target_row is None:
            continue
        parsed_impression = [
            (str(nid), int(label)) for nid, label in parse_impressions(behavior.impressions)
            if str(nid) in known_news
        ]
        candidates = [nid for nid, _ in parsed_impression]
        all_targets = [nid for nid, label in parsed_impression if label == 1]
        if len(candidates) < int(args.min_pool_size) or not all_targets:
            continue
        target_by_intent = {
            source: sorted(set(_list(getattr(target_row, f"{source}_target"))) & set(candidates))
            for source in SOURCES
        }
        active_sources = [source for source in SOURCES if target_by_intent[source]]
        if not active_sources:
            skipped_no_labeled_target += 1
            continue
        split = split_of[str(behavior.user_id)]
        history = [nid for nid in parse_history(behavior.history) if nid in known_news]
        session_n = min(int(args.session_clicks), len(history))
        session_ids = history[-session_n:] if session_n else []
        long_term_ids = history[:-session_n] if session_n else history
        long_term_ids = long_term_ids[-int(args.history_cap):]
        long_term_text = render_items(
            long_term_ids,
            title_of=title_of,
            abstract_of=abstract_of,
            cat_of=cat_of,
            sub_of=sub_of,
            entity_of=entity_of,
            cap=int(args.history_cap),
        )
        session_text = render_items(
            session_ids,
            title_of=title_of,
            abstract_of=abstract_of,
            cat_of=cat_of,
            sub_of=sub_of,
            entity_of=entity_of,
            cap=int(args.session_clicks),
        )
        candidate_text = render_candidates(
            candidates,
            title_of=title_of,
            abstract_of=abstract_of,
            cat_of=cat_of,
            sub_of=sub_of,
            entity_of=entity_of,
            seed=int(args.seed),
            impression_id=impression_id,
        )
        anchor_time = pd.Timestamp(behavior.time)
        zeitgeist_key = (
            anchor_time.floor("h") if zeitgeist_bucket == "hour_bucket" else anchor_time.normalize()
        )
        context = join_contexts(
            trending_by_hour.get(anchor_time.floor("h"), ""),
            zeitgeist_by_bucket.get(zeitgeist_key, ""),
        )
        trending_text, zeitgeist_text = split_context(context)
        pool_sizes.append(len(candidates))
        active_source_counts[len(active_sources)] += 1
        for source in active_sources:
            cap = int(getattr(args, f"max_{split}_rows"))
            if cap and len(rows[split]) >= cap:
                break
            source_targets = target_by_intent[source]
            ground_truth = {
                "anchor_impression_id": impression_id,
                "impression_id": impression_id,
                "user_id": str(behavior.user_id),
                "intent": source,
                "candidate_items": candidates,
                "target_items": source_targets,
            }
            rows[split].append({
                "data_source": f"mind_candidate_aware_{source}",
                "prompt": build_messages(
                    intent=source,
                    long_term_history=long_term_text,
                    current_session=session_text,
                    trending_context=trending_text,
                    zeitgeist_context=zeitgeist_text,
                    candidate_news=candidate_text,
                    template_version=args.template_version,
                ),
                "ability": f"candidate_aware_news_retrieval_{source}",
                "reward_model": {"style": "rule", "ground_truth": json.dumps(ground_truth)},
                "extra_info": {
                    "split": split,
                    "anchor_impression_id": impression_id,
                    "impression_id": impression_id,
                    "user_id": str(behavior.user_id),
                    "intent": source,
                    "n_history": len(history),
                    "n_candidates": len(candidates),
                    "n_targets": len(source_targets),
                    "next_k": 1,
                },
            })
            source_counts[(split, source)] += 1

    stats = {
        "split_rows": {split: len(values) for split, values in rows.items()},
        "source_rows": {
            f"{split}/{source}": int(source_counts[(split, source)])
            for split in ("train", "val", "test") for source in SOURCES
        },
        "active_sources_per_row": {str(k): int(v) for k, v in sorted(active_source_counts.items())},
        "candidate_pool": {
            "mean": float(np.mean(pool_sizes)) if pool_sizes else 0.0,
            "p50": float(np.percentile(pool_sizes, 50)) if pool_sizes else 0.0,
            "p90": float(np.percentile(pool_sizes, 90)) if pool_sizes else 0.0,
            "p99": float(np.percentile(pool_sizes, 99)) if pool_sizes else 0.0,
            "max": int(max(pool_sizes)) if pool_sizes else 0,
        },
        "skipped_no_labeled_target": int(skipped_no_labeled_target),
        "history_cap": int(args.history_cap),
        "session_clicks": int(args.session_clicks),
        "target_horizon": "current impression only (next-1)",
        "seed": int(args.seed),
        "targets_path": str(ppath(args.targets_path or "data/processed/targets_causal_zeitgeist.parquet")),
    }
    rows["_stats"] = [stats]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="data/processed/mind_candidate_aware_intent_next1")
    parser.add_argument("--history_cap", type=int, default=15)
    parser.add_argument("--session_clicks", type=int, default=3)
    parser.add_argument("--min_pool_size", type=int, default=2)
    parser.add_argument("--targets_path", default="")
    parser.add_argument("--trending_context_path", default="")
    parser.add_argument("--zeitgeist_context_path", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_user_frac", type=float, default=0.05)
    parser.add_argument("--test_user_frac", type=float, default=0.10)
    parser.add_argument("--max_train_rows", type=int, default=0)
    parser.add_argument("--max_val_rows", type=int, default=0)
    parser.add_argument("--max_test_rows", type=int, default=0)
    parser.add_argument("--rows_per_shard", type=int, default=10000)
    parser.add_argument("--template_version", default="v1", choices=["v1", "v2"])
    args = parser.parse_args()

    out_dir = ppath(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(args)
    stats = rows.pop("_stats")[0]
    for split, split_rows in rows.items():
        paths = []
        for shard_index, start in enumerate(range(0, len(split_rows), int(args.rows_per_shard))):
            path = out_dir / f"{split}-{shard_index:05d}.parquet"
            pd.DataFrame(split_rows[start:start + int(args.rows_per_shard)]).to_parquet(
                path, index=False, engine="pyarrow"
            )
            paths.append(path)
        print(f"{split}: {len(split_rows):,} rows -> {len(paths)} shards")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
