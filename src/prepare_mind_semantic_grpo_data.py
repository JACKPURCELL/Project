"""Build source-factorized MIND GRPO rows with strict current-plus-next click positions 0..4."""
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
from mind_direct_rl_prompt import split_context  # noqa: E402
from mind_intent_retrieval_prompt import build_intent_retrieval_messages  # noqa: E402
from mind_semantic_prompt import INTENT_LABELS, build_messages as build_current_messages  # noqa: E402
from mind_user_description_prompt import build_user_description_messages  # noqa: E402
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


def _list(value: Any) -> list:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value) if isinstance(value, (list, tuple, set)) else []


def _clean(value: Any, max_chars: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0]


def build_entity_lookup(news_meta: pd.DataFrame, labels: dict[str, str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in news_meta[["news_id", "entity_ids"]].itertuples(index=False):
        vals = []
        for eid in _list(r.entity_ids):
            label = labels.get(str(eid))
            if label:
                vals.append(str(label))
        out[str(r.news_id)] = vals
    return out


def render_items(
    news_ids: list[str],
    *,
    title_of: dict[str, str],
    abstract_of: dict[str, str],
    cat_of: dict[str, str],
    sub_of: dict[str, str],
    entity_of: dict[str, list[str]],
    cap: int,
) -> str:
    rows = []
    for nid in list(news_ids)[-int(cap):]:
        title = _clean(title_of.get(nid, ""), 180)
        if not title:
            continue
        cat = _clean(cat_of.get(nid, ""), 40)
        sub = _clean(sub_of.get(nid, ""), 60)
        abstract = _clean(abstract_of.get(nid, ""), 140)
        entities = ", ".join(entity_of.get(nid, [])[:3])
        meta = "/".join(x for x in (cat, sub) if x) or "news"
        detail = f" - {abstract}" if abstract else ""
        ent = f" | entities: {entities}" if entities else ""
        rows.append(f"- [{meta}] {title}{detail}{ent}")
    return "\n".join(rows) if rows else "none"


def user_split(users: list[str], seed: int, val_frac: float, test_frac: float) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    arr = np.array(sorted(set(users)))
    rng.shuffle(arr)
    n_val = max(1, int(len(arr) * val_frac))
    n_test = max(1, int(len(arr) * test_frac))
    val = set(arr[:n_val])
    test = set(arr[n_val:n_val + n_test])
    return {u: ("val" if u in val else "test" if u in test else "train") for u in arr}


def target_sources(targets: pd.DataFrame) -> dict[int, dict[str, set[str]]]:
    out: dict[int, dict[str, set[str]]] = {}
    for r in targets.itertuples(index=False):
        per_news: dict[str, set[str]] = {}
        for source in SOURCES:
            for nid in _list(getattr(r, f"{source}_target")):
                per_news.setdefault(str(nid), set()).add(source)
        out[int(r.impression_id)] = per_news
    return out


def strict_horizons(
    behaviors: pd.DataFrame,
    *,
    sources_by_imp: dict[int, dict[str, set[str]]],
    known_news: set[str],
    horizon_k: int,
) -> dict[int, list[dict[str, Any]]]:
    """Take all positive clicks first, then tag the exact positions 0..k-1 by intent."""
    out: dict[int, list[dict[str, Any]]] = {}
    ordered = behaviors.sort_values(["user_id", "time", "impression_id"])
    for _, group in ordered.groupby("user_id", sort=False):
        rows = list(group.itertuples(index=False))
        clicked_by_row = []
        for row in rows:
            parsed = [(str(nid), int(label)) for nid, label in parse_impressions(row.impressions)]
            clicked_by_row.append([nid for nid, label in parsed if label == 1 and nid in known_news])
        for i, row in enumerate(rows):
            events = []
            for j in range(i, len(rows)):
                origin = int(rows[j].impression_id)
                for nid in clicked_by_row[j]:
                    if len(events) >= int(horizon_k):
                        break
                    events.append({
                        "news_id": nid,
                        "origin_impression_id": origin,
                        "position": len(events),
                        "sources": sorted(sources_by_imp.get(origin, {}).get(nid, set())),
                    })
                if len(events) >= int(horizon_k):
                    break
            out[int(row.impression_id)] = events
    return out


def build_rows(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    cfg = load_config()
    paths = cfg["paths"]
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"]))
    targets_path = ppath(args.targets_path or paths["targets_parquet"])
    trending_path = ppath(args.trending_context_path or paths["trending_context_parquet"])
    zeitgeist_path = ppath(args.zeitgeist_context_path or paths["zeitgeist_context_parquet"])
    targets = pd.read_parquet(targets_path)
    trending = pd.read_parquet(trending_path)
    zeitgeist = pd.read_parquet(zeitgeist_path)

    lookups = load_news_lookups(news_meta)
    title_of = lookups["title_of"]
    abstract_of = lookups["abstract_of"]
    cat_of = lookups["cat_of"]
    sub_of = lookups["sub_of"]
    known_news = set(news_meta.news_id.astype(str))
    entity_of = build_entity_lookup(news_meta, load_entity_labels(cfg))

    tr = trending[~trending["is_empty"]]
    trending_by_hour = dict(zip(pd.to_datetime(tr["hour_bucket"]), tr["context_text"]))
    zg = zeitgeist[~zeitgeist["is_empty"]]
    zeitgeist_bucket = "hour_bucket" if "hour_bucket" in zg.columns else "day_bucket"
    zeitgeist_by_bucket = dict(zip(pd.to_datetime(zg[zeitgeist_bucket]), zg["context_text"]))

    sources_by_imp = target_sources(targets)
    pool_by_imp = {
        int(r.impression_id): [
            str(nid) for nid, _ in parse_impressions(r.impressions) if str(nid) in known_news
        ]
        for r in behaviors.itertuples(index=False)
    }
    horizons = strict_horizons(
        behaviors,
        sources_by_imp=sources_by_imp,
        known_news=known_news,
        horizon_k=int(args.horizon_k),
    )
    split_of = user_split(
        behaviors.user_id.astype(str).tolist(),
        seed=int(args.seed),
        val_frac=float(args.val_user_frac),
        test_frac=float(args.test_user_frac),
    )

    rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    source_counts = Counter()
    horizon_counts = Counter()
    behavior_by_imp = {int(r.impression_id): r for r in behaviors.itertuples(index=False)}
    prompt_builders = {
        "current": build_current_messages,
        "user_description": build_user_description_messages,
        "intent_retrieval": build_intent_retrieval_messages,
    }
    prompt_builder = prompt_builders[args.prompt_style]

    for anchor in targets.sort_values(["user_id", "time", "impression_id"]).itertuples(index=False):
        imp_id = int(anchor.impression_id)
        behavior = behavior_by_imp.get(imp_id)
        horizon = horizons.get(imp_id)
        if behavior is None or not horizon:
            continue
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
        anchor_time = pd.Timestamp(anchor.time)
        zeitgeist_key = (
            anchor_time.floor("h") if zeitgeist_bucket == "hour_bucket" else anchor_time.normalize()
        )
        context = join_contexts(
            trending_by_hour.get(anchor_time.floor("h"), ""),
            zeitgeist_by_bucket.get(zeitgeist_key, ""),
        )
        trending_text, zeitgeist_text = split_context(context)

        horizon_counts[len(horizon)] += 1
        for source in SOURCES:
            blocks: dict[int, list[str]] = {}
            positions = []
            for event in horizon:
                if source in {"trending", "zeitgeist"} and int(event["position"]) > int(
                    args.dynamic_intent_max_position
                ):
                    continue
                if source not in event["sources"]:
                    continue
                origin = int(event["origin_impression_id"])
                blocks.setdefault(origin, []).append(str(event["news_id"]))
                positions.append(int(event["position"]))
            if not blocks:
                continue
            split = split_of[str(anchor.user_id)]
            split_cap = int(getattr(args, f"max_{split}_rows"))
            if split_cap and len(rows[split]) >= split_cap:
                continue
            target_blocks = []
            for origin, target_items in blocks.items():
                target_blocks.append({
                    "origin_impression_id": origin,
                    "target_items": target_items,
                    "candidate_items": pool_by_imp.get(origin, []),
                })
            gt = {
                "anchor_impression_id": imp_id,
                "user_id": str(anchor.user_id),
                "intent": source,
                "horizon_size": len(horizon),
                "target_positions": positions,
                "target_blocks": target_blocks,
                "dynamic_intent_max_position": int(args.dynamic_intent_max_position),
            }
            rows[split].append({
                "data_source": f"mind_semantic_{source}",
                "prompt": prompt_builder(
                    intent=source,
                    long_term_history=long_term_text,
                    current_session=session_text,
                    trending_context=trending_text,
                    zeitgeist_context=zeitgeist_text,
                ),
                "ability": f"news_semantic_retrieval_{source}",
                "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
                "extra_info": {
                    "split": split,
                    "anchor_impression_id": imp_id,
                    "user_id": str(anchor.user_id),
                    "intent": source,
                    "intent_label": INTENT_LABELS[source],
                    "prompt_style": args.prompt_style,
                    "horizon_size": len(horizon),
                    "target_positions": positions,
                    "n_target_blocks": len(target_blocks),
                    "n_targets": sum(len(x["target_items"]) for x in target_blocks),
                    "dynamic_intent_max_position": int(args.dynamic_intent_max_position),
                },
            })
            source_counts[(split, source)] += 1

    for split in rows:
        cap = int(getattr(args, f"max_{split}_rows"))
        if cap:
            rows[split] = rows[split][:cap]
    rows["_stats"] = [{
        "split_rows": {split: len(values) for split, values in rows.items()},
        "source_rows": {f"{split}/{source}": int(source_counts[(split, source)])
                        for split in ("train", "val", "test") for source in SOURCES},
        "horizon_size_counts": {str(k): int(v) for k, v in sorted(horizon_counts.items())},
        "horizon_k": int(args.horizon_k),
        "session_clicks": int(args.session_clicks),
        "history_cap": int(args.history_cap),
        "prompt_style": args.prompt_style,
        "dynamic_intent_max_position": int(args.dynamic_intent_max_position),
        "seed": int(args.seed),
        "targets_path": str(targets_path),
        "trending_context_path": str(trending_path),
        "zeitgeist_context_path": str(zeitgeist_path),
    }]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/processed/mind_semantic_grpo")
    ap.add_argument("--horizon_k", type=int, default=5)
    ap.add_argument("--session_clicks", type=int, default=3)
    ap.add_argument("--history_cap", type=int, default=20)
    ap.add_argument("--targets_path", default="")
    ap.add_argument("--trending_context_path", default="")
    ap.add_argument("--zeitgeist_context_path", default="")
    ap.add_argument(
        "--dynamic_intent_max_position",
        type=int,
        default=0,
        help="Maximum click position rewarded for Trending/Zeitgeist; 0 keeps them current-moment causal.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_user_frac", type=float, default=0.05)
    ap.add_argument("--test_user_frac", type=float, default=0.10)
    ap.add_argument("--max_train_rows", type=int, default=0)
    ap.add_argument("--max_val_rows", type=int, default=0)
    ap.add_argument("--max_test_rows", type=int, default=0)
    ap.add_argument("--rows_per_shard", type=int, default=20000)
    ap.add_argument(
        "--prompt_style",
        choices=("current", "user_description", "intent_retrieval"),
        default="intent_retrieval",
    )
    args = ap.parse_args()

    out_dir = ppath(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(args)
    stats = rows.pop("_stats")[0]
    for split, split_rows in rows.items():
        shard_size = max(1, int(args.rows_per_shard))
        paths = []
        for shard_idx, start in enumerate(range(0, len(split_rows), shard_size)):
            shard_rows = split_rows[start:start + shard_size]
            path = out_dir / f"{split}-{shard_idx:05d}.parquet"
            pd.DataFrame(shard_rows).to_parquet(
                path,
                index=False,
                engine="pyarrow",
                row_group_size=len(shard_rows),
            )
            paths.append(path)
        print(f"{split}: {len(split_rows):,} -> {len(paths)} shards in {out_dir}")
    stats["rows_per_shard"] = int(args.rows_per_shard)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
