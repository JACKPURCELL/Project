"""Prepare MIND direct-GRPO data: one joint prompt per user moment, no SFT warmup.

Policy input contains profile/session/context only. Candidate pools and target IDs are stored
only in reward_model.ground_truth for the frozen reward scorer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mind_direct_rl_prompt import build_joint_messages, split_context  # noqa: E402
from sft_common import (  # noqa: E402
    SOURCES,
    load_config,
    load_news_lookups,
    parse_history,
    ppath,
    render_profile,
    render_session,
)


def render_history_items(news_ids: list[str], title_of: dict, cat_of: dict, cap: int = 20) -> str:
    ids = list(news_ids or [])[-cap:]
    lines = []
    for nid in ids:
        title = title_of.get(nid)
        if title:
            lines.append(f"- [{cat_of.get(nid, '?')}] {title}")
    return "\n".join(lines) if lines else "none"


def pool_of_impression(beh: pd.DataFrame) -> dict[int, list[str]]:
    return dict(zip(
        beh.impression_id,
        beh.impressions.map(lambda s: [t[:t.rfind("-")] for t in str(s).split()] if s else []),
    ))


def build_future_for_selected(targets: pd.DataFrame, selected_imps: set[int], future_k: int) -> dict:
    """Compute current-plus-next source-tagged clicks for selected impressions.

    The direct-RL reward should train the policy to retrieve the item(s) clicked in the
    current candidate pool, then use later clicks only to fill the near-future horizon.
    """
    selected_users = set(targets.loc[targets.impression_id.isin(selected_imps), "user_id"].tolist())
    t = targets[targets.user_id.isin(selected_users)].sort_values(["user_id", "time"]).reset_index(drop=True)
    by_imp_news_sources: dict[int, dict[str, set[str]]] = {}
    for r in t.itertuples(index=False):
        m: dict[str, set[str]] = {}
        for s in SOURCES:
            for nid in getattr(r, f"{s}_target"):
                m.setdefault(nid, set()).add(s)
        by_imp_news_sources[int(r.impression_id)] = m

    out = {}
    for _, g in t.groupby("user_id", sort=False):
        rows = list(g.itertuples(index=False))
        n = len(rows)
        for i in range(n):
            imp = int(rows[i].impression_id)
            if imp not in selected_imps:
                continue
            fut_news, origin = [], {}
            fut_src = {s: [] for s in SOURCES}
            for j in range(i, n):
                src_imp = int(rows[j].impression_id)
                for nid, srcs in by_imp_news_sources.get(src_imp, {}).items():
                    if len(fut_news) >= future_k:
                        break
                    fut_news.append(nid)
                    origin.setdefault(nid, src_imp)
                    for s in srcs:
                        fut_src[s].append(nid)
                if len(fut_news) >= future_k:
                    break
            rec = {s: fut_src[s] for s in SOURCES}
            rec["_future_all"] = fut_news
            rec["_origin"] = origin
            out[imp] = rec
    return out


def build_rows(cfg: dict, split: str, max_rows: int = 0) -> list[dict]:
    rng = np.random.default_rng(int(cfg["seed"]))
    paths = cfg["paths"]
    samples = pd.read_parquet(ppath(paths["sft_conflict_samples_parquet"]))
    targets = pd.read_parquet(ppath(paths["targets_parquet"]))
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"]))
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    lk = load_news_lookups(news_meta)
    title_of, cat_of = lk["title_of"], lk["cat_of"]

    # Deterministic user split, independent from SFT parquet.
    users = np.array(sorted(samples.user_id.unique()))
    rng.shuffle(users)
    val_frac = float(cfg.get("grpo", {}).get("val_user_frac", 0.05))
    test_frac = float(cfg.get("grpo", {}).get("test_user_frac", 0.10))
    n_val = max(1, int(len(users) * val_frac))
    n_test = max(1, int(len(users) * test_frac))
    val_users = set(users[:n_val])
    test_users = set(users[n_val:n_val + n_test])
    if split == "train":
        df = samples[~samples.user_id.isin(val_users | test_users)].copy()
    elif split == "val":
        df = samples[samples.user_id.isin(val_users)].copy()
    elif split == "test":
        df = samples[samples.user_id.isin(test_users)].copy()
    else:
        raise ValueError(f"unknown split: {split}")
    if max_rows:
        df = df.head(max_rows).copy()

    future_k = int(cfg["target"]["future_k"])
    future = build_future_for_selected(targets, set(int(x) for x in df.impression_id), future_k)
    pools_by_imp = pool_of_impression(behaviors)
    known_news = set(news_meta.news_id.tolist())
    out = []

    for idx, r in enumerate(df.itertuples(index=False)):
        fut = future.get(r.impression_id, {})
        origin = fut.get("_origin", {})
        source_targets = {}
        pool_by_target = {}
        for s in SOURCES:
            tg = [t for t in fut.get(s, []) if t in known_news and t in origin]
            source_targets[s] = tg
            for t in tg:
                if t not in pool_by_target:
                    pool = [p for p in pools_by_imp.get(origin[t], []) if p in known_news]
                    pool_by_target[t] = pool
        if not any(source_targets.values()):
            continue

        prof = {
            "interests": getattr(r, "profile_interests", []),
            "profile_summary": getattr(r, "profile_summary", ""),
            "profile_nl": getattr(r, "profile_nl", ""),
        }
        profile_text = render_profile(prof, cfg["profile"]["render"])
        profile_history = list(getattr(r, "profile_history", []))
        recent_history = render_history_items(profile_history, title_of, cat_of)
        session = render_session(list(getattr(r, "session_items", [])), title_of, cat_of)
        trending_context, zeitgeist_context = split_context(getattr(r, "context_text", "") or "")
        messages = build_joint_messages(
            user_profile=profile_text,
            recent_click_history=recent_history,
            current_session=session,
            trending_context=trending_context,
            zeitgeist_context=zeitgeist_context,
        )
        gt = {
            "impression_id": int(r.impression_id),
            "user_id": r.user_id,
            "source_targets": source_targets,
            "pool_by_target": pool_by_target,
        }
        out.append({
            "data_source": "mind_direct_rl",
            "prompt": messages,
            "ability": "news_retrieval",
            "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
            "extra_info": {
                "split": split,
                "index": idx,
                "impression_id": int(r.impression_id),
                "user_id": r.user_id,
                "sample_kind": getattr(r, "sample_kind", "continuation"),
                "n_applicable_sources": int(sum(bool(source_targets[s]) for s in SOURCES)),
            },
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    ap.add_argument("--max_rows", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config()
    grpo = cfg.get("grpo", {})
    out_dir = ppath(grpo.get("data_dir", "data/processed/grpo_direct"))
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        rows = build_rows(cfg, split, args.max_rows)
        path = out_dir / f"{split}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        print(f"{split}: {len(rows):,} rows -> {path}")


if __name__ == "__main__":
    main()
