"""Merge step — assemble the train-ready Amazon Beauty table (H1; Amazon does NOT verify H2).

One row = one leave-one-out target (user's last purchase). Combines:
  - target item info (id / title / finest-category)
  - 3 source flags: Personalized / Exploratory / Trending(7-day, T-A)
  - novelty_score (continuous Exploratory fallback)
  - PROFILE: full history MINUS session (long-term), as title+category text, capped
  - SESSION: last<=3 purchases INTERSECT within-30-days (near-term proxy; may be EMPTY)
  - has_session / profile_len  → natural buckets (session-present vs cold-start-like)

Honest caveats baked into the report:
  * interactions = REVIEWED purchases (survivorship + positive bias: 79% are >=4 star).
  * session has review bias + Amazon has no browse stream → H2's PRIMARY evidence stays on MIND.
  * Amazon's session empty/non-empty split is itself a natural near-signal vs cold-start contrast.

Run: python src/build_amazon_dataset.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(PROJECT_ROOT / "config_amazon.yaml") as f:
        return yaml.safe_load(f)


def fmt_items(item_ids, title_of, cat_of, cap=None):
    """Render a list of item_ids as [{'item','title','cat'}...], newest-last, optional cap (keep newest)."""
    if cap is not None and len(item_ids) > cap:
        item_ids = item_ids[-cap:]
    out = []
    for it in item_ids:
        out.append({"item": it, "title": title_of.get(it, ""), "cat": cat_of.get(it)})
    return out


def main() -> None:
    cfg = load_config()
    scfg = cfg["session"]
    last_k = int(scfg["last_k"])
    within_days = float(scfg["within_days"])
    prof_cap = int(scfg["profile_max_items"])
    chosen = cfg["trending"]["chosen_window"]  # "A" = 7-day
    trend_col = {"A": "is_trending_A", "B": "is_trending_B", "C": "is_trending_C"}[chosen]

    print("Loading interactions + meta + P/E + Trending...")
    inter = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["interactions_parquet"])
    meta = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["item_meta_parquet"])
    pe = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["targets_pe_parquet"])
    tr = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["targets_trending_parquet"])

    title_of = dict(zip(meta["item_id"], meta["title"]))
    cat_of = dict(zip(meta["item_id"], meta["cat_fine"]))

    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    # leave-one-out: target = last row per user; history = the rest
    last_idx = inter.groupby("user_id").tail(1).index
    targets = inter.loc[last_idx, ["user_id", "item_id", "dt"]].rename(
        columns={"item_id": "target_item", "dt": "target_dt"}
    ).reset_index(drop=True)
    hist = inter.drop(index=last_idx).copy()

    # attach target time to history; compute rank-from-end + days-before-target
    hist = hist.merge(targets[["user_id", "target_dt"]], on="user_id", how="left")
    hist["days_before"] = (hist["target_dt"] - hist["dt"]).dt.total_seconds() / 86400.0
    hist = hist.sort_values(["user_id", "timestamp"], kind="mergesort")
    hist["rank_end"] = hist.groupby("user_id").cumcount(ascending=False)  # 0 = most recent

    # SESSION mask: last_k AND within_days  ;  PROFILE = the rest
    sess_mask = (hist["rank_end"] < last_k) & (hist["days_before"] <= within_days)
    hist_sess = hist[sess_mask]
    hist_prof = hist[~sess_mask]

    print("Aggregating per-user PROFILE / SESSION item lists...")
    # ordered (oldest->newest) item lists
    prof_items = hist_prof.groupby("user_id")["item_id"].apply(list).to_dict()
    sess_items = hist_sess.groupby("user_id")["item_id"].apply(list).to_dict()

    # ---------- assemble rows ----------
    pe_idx = pe.set_index("user_id")
    tr_idx = tr.set_index("user_id")

    rows = []
    n = len(targets)
    log_every = max(1, n // 10)
    for i, (uid, titem, tdt) in enumerate(
        zip(targets["user_id"].values, targets["target_item"].values, targets["target_dt"].values)
    ):
        if i % log_every == 0:
            print(f"    {i:,}/{n:,}")
        p_items = prof_items.get(uid, [])
        s_items = sess_items.get(uid, [])
        pe_row = pe_idx.loc[uid] if uid in pe_idx.index else None
        tr_row = tr_idx.loc[uid] if uid in tr_idx.index else None
        rows.append({
            "user_id": uid,
            "target_item": titem,
            "target_title": title_of.get(titem, ""),
            "target_cat": cat_of.get(titem),
            "is_personalized": bool(pe_row["is_personalized"]) if pe_row is not None else False,
            "is_exploratory": bool(pe_row["is_exploratory"]) if pe_row is not None else False,
            "is_trending": bool(tr_row[trend_col]) if tr_row is not None else False,
            "novelty_score": float(pe_row["novelty_score"]) if pe_row is not None else np.nan,
            "profile": fmt_items(p_items, title_of, cat_of, cap=prof_cap),
            "session": fmt_items(s_items, title_of, cat_of),   # may be empty
            "profile_len": len(p_items) if len(p_items) <= prof_cap else prof_cap,
            "session_len": len(s_items),
            "has_session": len(s_items) > 0,
        })

    ds = pd.DataFrame(rows)
    out = PROJECT_ROOT / cfg["paths_merged"]
    ds.to_parquet(out, index=False)

    # ---------- report ----------
    n = len(ds)
    print("\n" + "=" * 68)
    print("MERGED TRAIN-READY TABLE — Amazon Beauty (H1)")
    print("=" * 68)
    print(f"rows (leave-one-out targets): {n:,}")
    print(f"trending window chosen: T-{chosen} ({cfg['trending']['window_a_days'] if chosen=='A' else cfg['trending']['window_b_days']}-day)\n")

    print("source flags (per target):")
    for col, name in [("is_personalized", "Personalized"), ("is_exploratory", "Exploratory"),
                      ("is_trending", "Trending(7d)")]:
        c = int(ds[col].sum())
        print(f"  {name:16s}{c:>10,}  ({c/n:.1%})")
    multi = (ds["is_personalized"].astype(int) + ds["is_exploratory"].astype(int)
             + ds["is_trending"].astype(int))
    print(f"  targets with >=1 source: {(multi>=1).sum():,} ({(multi>=1).mean():.1%})")
    print(f"  targets with >=2 sources: {(multi>=2).sum():,} ({(multi>=2).mean():.1%})")
    print(f"  targets with 0 source   : {(multi==0).sum():,} ({(multi==0).mean():.1%})")

    print(f"\nPROFILE length: mean {ds['profile_len'].mean():.1f}, median {ds['profile_len'].median():.0f}, "
          f">=3: {(ds['profile_len']>=3).mean():.1%}")
    print(f"SESSION presence: non-empty {ds['has_session'].sum():,} ({ds['has_session'].mean():.1%}), "
          f"empty {(~ds['has_session']).sum():,} ({(~ds['has_session']).mean():.1%})")
    print(f"  non-empty session size: mean {ds.loc[ds['has_session'],'session_len'].mean():.2f}")

    # interest-drift stat (the thing user asked, without faking session):
    # target category NOT in profile categories at all (drift in the back of the sequence)
    print("\n[interest drift] target cat ∉ profile cats (back-of-sequence novelty):")
    prof_cats = ds["profile"].apply(lambda lst: {x["cat"] for x in lst if x["cat"]})
    drift = [tc not in pc if tc else False for tc, pc in zip(ds["target_cat"], prof_cats)]
    print(f"  {sum(drift):,} ({np.mean(drift):.1%}) targets are a category the PROFILE never contains")

    # H2-relevant: among session-present users, does session category differ from profile?
    sub = ds[ds["has_session"]].copy()
    def sess_shift(r):
        pc = {x["cat"] for x in r["profile"] if x["cat"]}
        sc = {x["cat"] for x in r["session"] if x["cat"]}
        return len(sc - pc) > 0 if sc else False
    shift = sub.apply(sess_shift, axis=1)
    print(f"\n[H2 precondition] among {len(sub):,} session-present users, "
          f"session introduces a NEW category vs profile: {shift.sum():,} ({shift.mean():.1%})")
    print("  → these are the (weak, review-biased) H2 'shift' samples on Amazon; "
          "primary H2 evidence stays on MIND.")
    print("=" * 68)
    print(f"\nSaved: {cfg['paths_merged']}")

    # one concrete example
    ex = ds[ds["has_session"] & ds["is_exploratory"]].head(1)
    if len(ex):
        r = ex.iloc[0]
        print("\n--- example row (session-present, exploratory target) ---")
        print(f"PROFILE ({r['profile_len']}): " + " | ".join(f"{x['title'][:30]}[{x['cat']}]" for x in r["profile"][:5]))
        print(f"SESSION ({r['session_len']}): " + " | ".join(f"{x['title'][:30]}[{x['cat']}]" for x in r["session"]))
        print(f"TARGET: {r['target_title'][:40]} [{r['target_cat']}]  "
              f"(P={r['is_personalized']}, E={r['is_exploratory']}, T={r['is_trending']})")


if __name__ == "__main__":
    main()
