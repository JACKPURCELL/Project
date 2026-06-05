"""Step 1 — load MIND-small (train+dev), compute first_seen, parse entities, print profile.

Run:
    python src/load_data.py            # uses config.yaml in project root
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BEHAVIORS_COLS = ["impression_id", "user_id", "time", "history", "impressions"]
NEWS_COLS = [
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities",
]


def load_config(project_root: Path) -> dict:
    with open(project_root / "config.yaml", "r") as f:
        return yaml.safe_load(f)


def _read_behaviors(path: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=BEHAVIORS_COLS,
        dtype={
            "impression_id": np.int64,
            "user_id": "string",
            "time": "string",
            "history": "string",
            "impressions": "string",
        },
        keep_default_na=False,
        na_values=[""],
    )
    df["split"] = split
    df["time"] = pd.to_datetime(df["time"], format="%m/%d/%Y %I:%M:%S %p", errors="raise")
    return df


def _read_news(path: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=NEWS_COLS,
        dtype="string",
        keep_default_na=False,
        na_values=[""],
        quoting=3,  # csv.QUOTE_NONE — entity JSON contains quotes that confuse default parser
    )
    df["split"] = split
    return df


def _parse_entities(entity_str: str | float | None) -> list[str]:
    """Return list of WikidataIds (deduped, in order). Empty list on missing/invalid."""
    if entity_str is None or (isinstance(entity_str, float) and pd.isna(entity_str)):
        return []
    s = str(entity_str).strip()
    if not s or s == "[]":
        return []
    try:
        items = json.loads(s)
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        wid = it.get("WikidataId")
        if isinstance(wid, str) and wid and wid not in seen:
            seen.add(wid)
            out.append(wid)
    return out


def _parse_entities_with_labels(entity_str: str | float | None) -> list[tuple[str, str]]:
    """Return list of (WikidataId, Label) pairs. Empty list on missing/invalid."""
    if entity_str is None or (isinstance(entity_str, float) and pd.isna(entity_str)):
        return []
    s = str(entity_str).strip()
    if not s or s == "[]":
        return []
    try:
        items = json.loads(s)
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    out: list[tuple[str, str]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        wid = it.get("WikidataId")
        label = it.get("Label", "")
        if isinstance(wid, str) and wid:
            out.append((wid, str(label) if label is not None else ""))
    return out


def build_entity_vocab(news_train: pd.DataFrame, news_dev: pd.DataFrame) -> pd.DataFrame:
    """Map each WikidataId → its (most common) Label, scanning both title & abstract entities."""
    combined = pd.concat([news_train, news_dev], ignore_index=True)
    combined = combined.drop_duplicates(subset=["news_id"], keep="first")
    label_counts: dict[str, Counter] = {}
    for col in ("title_entities", "abstract_entities"):
        for cell in combined[col].values:
            for wid, label in _parse_entities_with_labels(cell):
                if not label:
                    continue
                label_counts.setdefault(wid, Counter())[label] += 1
    rows = []
    for wid, counter in label_counts.items():
        best_label = counter.most_common(1)[0][0]
        rows.append((wid, best_label))
    return pd.DataFrame(rows, columns=["entity_id", "label"])


def _expand_impressions(impressions_str: str | float | None) -> list[tuple[str, int]]:
    """'N20486-0 N55689-1' -> [('N20486', 0), ('N55689', 1)]"""
    if impressions_str is None or (isinstance(impressions_str, float) and pd.isna(impressions_str)):
        return []
    out: list[tuple[str, int]] = []
    for tok in str(impressions_str).split():
        if "-" not in tok:
            continue
        nid, lab = tok.rsplit("-", 1)
        try:
            out.append((nid, int(lab)))
        except ValueError:
            continue
    return out


def build_news_meta(news_train: pd.DataFrame, news_dev: pd.DataFrame) -> pd.DataFrame:
    """Merge news rows from train+dev. Same news_id can appear in both — keep first occurrence."""
    combined = pd.concat([news_train, news_dev], ignore_index=True)
    combined = combined.drop_duplicates(subset=["news_id"], keep="first").reset_index(drop=True)
    title_ents = combined["title_entities"].map(_parse_entities)
    abs_ents = combined["abstract_entities"].map(_parse_entities)
    entity_ids = [
        list(dict.fromkeys(list(t) + list(a)))  # union, preserve order, dedupe
        for t, a in zip(title_ents, abs_ents)
    ]
    out = pd.DataFrame(
        {
            "news_id": combined["news_id"],
            "category": combined["category"],
            "subcategory": combined["subcategory"],
            "title": combined["title"].fillna(""),
            "abstract": combined["abstract"].fillna(""),
            "url": combined["url"].fillna(""),
            "entity_ids": entity_ids,
        }
    )
    return out


def build_first_seen(behaviors_train: pd.DataFrame, behaviors_dev: pd.DataFrame) -> pd.DataFrame:
    """For each news_id, the earliest time it appears in any impression's Impressions list."""
    rows: list[tuple[str, pd.Timestamp]] = []
    for df in (behaviors_train, behaviors_dev):
        # vectorised explode
        imp_lists = df["impressions"].fillna("").str.split()
        time_arr = df["time"].values
        for tlist, t in zip(imp_lists, time_arr):
            if not tlist:
                continue
            for tok in tlist:
                # tok = "N20486-0"
                dash = tok.rfind("-")
                if dash <= 0:
                    continue
                nid = tok[:dash]
                rows.append((nid, t))
    if not rows:
        return pd.DataFrame({"news_id": pd.Series(dtype="string"), "first_seen_time": pd.Series(dtype="datetime64[ns]")})
    fs = pd.DataFrame(rows, columns=["news_id", "first_seen_time"])
    fs = fs.groupby("news_id", as_index=False, sort=False)["first_seen_time"].min()
    return fs


def print_profile(
    behaviors_train: pd.DataFrame,
    behaviors_dev: pd.DataFrame,
    news_meta: pd.DataFrame,
    first_seen: pd.DataFrame,
) -> None:
    print("\n" + "=" * 60)
    print("STEP 1 — DATA PROFILE")
    print("=" * 60)

    n_train = len(behaviors_train)
    n_dev = len(behaviors_dev)
    print(f"\nbehaviors rows         : train={n_train:,}  dev={n_dev:,}  total={n_train + n_dev:,}")

    all_beh = pd.concat([behaviors_train, behaviors_dev], ignore_index=True)
    n_users = all_beh["user_id"].nunique()
    print(f"unique users (combined): {n_users:,}")

    # unique news from impressions
    imp_lists = all_beh["impressions"].fillna("").str.split()
    news_seen: set[str] = set()
    for lst in imp_lists:
        for tok in lst:
            dash = tok.rfind("-")
            if dash > 0:
                news_seen.add(tok[:dash])
    print(f"unique news in impressions: {len(news_seen):,}")
    print(f"unique news in news.tsv  : {len(news_meta):,}")

    # Cold-start (history empty) rate
    empty_hist_train = behaviors_train["history"].isna() | (behaviors_train["history"].fillna("").str.len() == 0)
    empty_hist_dev = behaviors_dev["history"].isna() | (behaviors_dev["history"].fillna("").str.len() == 0)
    print(
        f"empty-history rows     : train={empty_hist_train.mean():.3%} ({empty_hist_train.sum():,})  "
        f"dev={empty_hist_dev.mean():.3%} ({empty_hist_dev.sum():,})"
    )

    # Avg impression length / clicks
    imp_len = imp_lists.map(len)
    clicks = []
    for lst in imp_lists:
        c = 0
        for tok in lst:
            if tok.endswith("-1"):
                c += 1
        clicks.append(c)
    clicks_arr = np.array(clicks)
    print(f"avg impression len     : {imp_len.mean():.2f}  (median {imp_len.median():.0f})")
    print(f"avg clicks/impression  : {clicks_arr.mean():.2f}  (median {np.median(clicks_arr):.0f})")
    print(f"impressions w/ >=1 click: {(clicks_arr >= 1).mean():.3%}")

    # Time range
    print(f"time range (train)     : {behaviors_train['time'].min()}  →  {behaviors_train['time'].max()}")
    print(f"time range (dev)       : {behaviors_dev['time'].min()}  →  {behaviors_dev['time'].max()}")
    print(f"time range (combined)  : {all_beh['time'].min()}  →  {all_beh['time'].max()}")
    span = (all_beh["time"].max() - all_beh["time"].min())
    print(f"combined span          : {span}")

    # Category dist
    print("\ncategory distribution (news.tsv):")
    cat_counts = news_meta["category"].value_counts()
    total_news = len(news_meta)
    for cat, c in cat_counts.items():
        print(f"  {cat:20s}  {c:7,d}  ({c/total_news:.2%})")
    print(f"  -> {len(cat_counts)} unique categories")

    # Abstract / Entities empty rate
    abs_empty = (news_meta["abstract"].fillna("").str.len() == 0).mean()
    ents_empty = news_meta["entity_ids"].map(len).eq(0).mean()
    print(f"\nabstract empty rate    : {abs_empty:.3%}")
    print(f"entity-list empty rate : {ents_empty:.3%}")

    # Mismatch: news in impressions but missing meta
    in_meta = set(news_meta["news_id"].tolist())
    missing_meta = news_seen - in_meta
    extra_meta = in_meta - news_seen
    print(
        f"\nmismatch news in impressions but NOT in news.tsv: {len(missing_meta):,} "
        f"({len(missing_meta)/max(1,len(news_seen)):.3%})"
    )
    print(f"news in news.tsv but never appear in impressions : {len(extra_meta):,}")

    print(f"\nfirst_seen entries     : {len(first_seen):,}  "
          f"(range {first_seen['first_seen_time'].min()} → {first_seen['first_seen_time'].max()})")
    print("=" * 60 + "\n")


def main() -> None:
    project_root = Path("/Users/jcliang/Desktop/Project")
    cfg = load_config(project_root)
    use_splits = cfg.get("use_splits", ["train", "dev"])
    print(f"use_splits = {use_splits}")

    train_dir = project_root / cfg["paths"]["train_dir"]
    dev_dir = project_root / cfg["paths"]["dev_dir"]
    processed_dir = project_root / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("Loading behaviors...")
    behaviors_train = _read_behaviors(train_dir / "behaviors.tsv", "train") if "train" in use_splits else None
    behaviors_dev = _read_behaviors(dev_dir / "behaviors.tsv", "dev") if "dev" in use_splits else None

    print("Loading news (always read both — news_meta is a global lookup, no leakage risk)...")
    news_train = _read_news(train_dir / "news.tsv", "train")
    news_dev = _read_news(dev_dir / "news.tsv", "dev")

    print("Building news_meta (parsing entities)...")
    news_meta = build_news_meta(news_train, news_dev)

    print("Building entity_vocab (WikidataId → Label)...")
    entity_vocab = build_entity_vocab(news_train, news_dev)
    print(f"  entity_vocab entries: {len(entity_vocab):,}")

    print("Building first_seen (only over splits in use_splits)...")
    fs_inputs = []
    if behaviors_train is not None:
        fs_inputs.append(behaviors_train)
    if behaviors_dev is not None:
        fs_inputs.append(behaviors_dev)
    if len(fs_inputs) == 1:
        first_seen = build_first_seen(fs_inputs[0], fs_inputs[0].iloc[0:0])
    else:
        first_seen = build_first_seen(fs_inputs[0], fs_inputs[1])

    print("Writing parquet outputs...")
    behs_to_save = [b for b in (behaviors_train, behaviors_dev) if b is not None]
    all_beh = pd.concat(behs_to_save, ignore_index=True)
    all_beh["history"] = all_beh["history"].fillna("").astype(str)
    all_beh["impressions"] = all_beh["impressions"].fillna("").astype(str)
    all_beh.to_parquet(project_root / cfg["paths"]["behaviors_parquet"], index=False)
    news_meta.to_parquet(project_root / cfg["paths"]["news_meta_parquet"], index=False)
    first_seen.to_parquet(project_root / cfg["paths"]["news_first_seen_parquet"], index=False)
    entity_vocab.to_parquet(project_root / cfg["paths"]["entity_vocab_parquet"], index=False)

    # Profile prints only the splits actually loaded
    bt = behaviors_train if behaviors_train is not None else all_beh.iloc[0:0].copy()
    bd = behaviors_dev if behaviors_dev is not None else all_beh.iloc[0:0].copy()
    print_profile(bt, bd, news_meta, first_seen)

    print("OUTPUTS:")
    print(f"  {cfg['paths']['behaviors_parquet']}")
    print(f"  {cfg['paths']['news_meta_parquet']}")
    print(f"  {cfg['paths']['news_first_seen_parquet']}")


if __name__ == "__main__":
    main()
