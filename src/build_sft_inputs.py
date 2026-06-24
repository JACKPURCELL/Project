"""SFT Step 2 — JOINT input rows with FUTURE-CLICK targets + dynamic allocation (2026-06-16).

One row per user-moment. Target = the user's NEXT up-to-future_k clicks (from later
impressions), each tagged by the source(s) it qualified for in its own impression. Per-intent
allocation count = clamp(#future clicks tagged that intent, min_per_intent, max_per_intent).

Fields per row:
  PROFILE/SESSION/CONTEXT as before; target_<source> = future clicks for that source;
  alloc_<source> = how many queries that intent should emit; future_all = ordered next-k ids
  (for next-k recall eval).

Output: data/processed/sft_inputs.parquet. Run: python src/build_sft_inputs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    SOURCES,
    allocation_counts,
    build_future_targets,
    join_contexts,
    load_config,
    parse_history,
    ppath,
)


def build_session(hist_ids, first_seen_of, t, cfg_session) -> list[str]:
    max_clicks = int(cfg_session["max_clicks"])
    tail = hist_ids[-max_clicks:] if hist_ids else []
    if not cfg_session.get("apply_window", False):
        return tail
    window = pd.Timedelta(hours=float(cfg_session["window_hours"]))
    keep_missing = bool(cfg_session.get("include_missing_first_seen", True))
    t_ts = pd.Timestamp(t)
    out = []
    for nid in tail:
        fs = first_seen_of.get(nid)
        if fs is None:
            if keep_missing:
                out.append(nid)
            continue
        if (t_ts - pd.Timestamp(fs)) <= window:
            out.append(nid)
    return out


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    cfg_session = cfg["session"]
    tgt_cfg = cfg["target"]
    alloc_cfg = cfg["allocation"]
    mode = tgt_cfg["mode"]
    future_k = int(tgt_cfg["future_k"])
    min_per, max_per = int(alloc_cfg["min_per_intent"]), int(alloc_cfg["max_per_intent"])

    print("Loading inputs...")
    targets = pd.read_parquet(ppath(paths["targets_parquet"]))
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"])).drop_duplicates("user_id")
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    first_seen = pd.read_parquet(ppath(paths["news_first_seen_parquet"]))
    trending_ctx = pd.read_parquet(ppath(paths["trending_context_parquet"]))
    zeitgeist_ctx = pd.read_parquet(ppath(paths["zeitgeist_context_parquet"]))

    profiles_path = ppath(paths["user_profiles_parquet"])
    have_profiles = profiles_path.exists()
    prof_by_user = (pd.read_parquet(profiles_path).drop_duplicates("user_id")
                    .set_index("user_id").to_dict("index")) if have_profiles else {}
    print(f"  profiles: {len(prof_by_user):,} users" if have_profiles
          else "  !! no profiles yet (PROFILE fields empty)")

    first_seen_of = dict(zip(first_seen["news_id"], pd.to_datetime(first_seen["first_seen_time"])))
    hist_of = dict(zip(behaviors["user_id"], behaviors["history"].map(parse_history)))
    tr = trending_ctx[~trending_ctx["is_empty"]]
    trending_by_hour = dict(zip(pd.to_datetime(tr["hour_bucket"]), tr["context_text"]))
    zg = zeitgeist_ctx[~zeitgeist_ctx["is_empty"]]
    zeitgeist_by_day = dict(zip(pd.to_datetime(zg["day_bucket"]), zg["context_text"]))

    # Future-click targets per impression (the key change).
    if mode == "future_clicks":
        print(f"Rolling future-click targets (k={future_k})...")
        fut = build_future_targets(targets, future_k)
    else:
        fut = None

    print("Building JOINT rows...")
    rows = []
    n = len(targets)
    log_every = max(1, n // 20)
    for i, r in enumerate(targets.itertuples(index=False)):
        if i % log_every == 0:
            print(f"  {i:,}/{n:,} ({100*i/n:.0f}%)")
        imp_id = int(r.impression_id)
        if mode == "future_clicks":
            fr = fut.get(imp_id, {})
            tg = {s: list(fr.get(s, [])) for s in SOURCES}
            future_all = list(fr.get("_future_all", []))
        else:
            tg = {s: list(getattr(r, f"{s}_target")) for s in SOURCES}
            future_all = []
        # keep rows with >=1 future click in some source OR (future mode) any future click at all
        if not any(tg.values()) and not future_all:
            continue

        uid, t = r.user_id, r.time
        hist = hist_of.get(uid, [])
        session_items = build_session(hist, first_seen_of, t, cfg_session)
        session_set = set(session_items)
        profile_history = [h for h in hist if h not in session_set]
        prof = prof_by_user.get(uid, {})
        context_text = join_contexts(trending_by_hour.get(pd.Timestamp(t).floor("h"), ""),
                                     zeitgeist_by_day.get(pd.Timestamp(t).normalize(), ""))
        alloc = allocation_counts(tg, min_per, max_per)
        interests = prof.get("interests")
        rows.append({
            "impression_id": imp_id, "user_id": uid, "time": t,
            "session_items": session_items,
            "profile_history": profile_history, "n_profile_history": len(profile_history),
            "n_session": len(session_items),
            "profile_interests": [str(x) for x in (interests if interests is not None else [])],
            "profile_summary": prof.get("profile_summary") or "",
            "profile_nl": prof.get("profile_nl") or "",
            "context_text": context_text,
            **{f"target_{s}": tg[s] for s in SOURCES},
            **{f"alloc_{s}": alloc[s] for s in SOURCES},
            "future_all": future_all,
            "n_future": len(future_all),
            "sample_kind": "continuation",
        })

    df = pd.DataFrame(rows)
    df.to_parquet(ppath(paths["sft_inputs_parquet"]), index=False)

    # ---- Report ----
    print("\n" + "=" * 72)
    print(f"STEP 2 — JOINT ROWS  (target mode={mode}, k={future_k}, alloc {min_per}-{max_per})")
    print("=" * 72)
    print(f"rows: {len(df):,} | users: {df['user_id'].nunique():,}")
    print("\nfuture clicks per row (n_future):")
    print(df["n_future"].describe(percentiles=[.5, .9]).round(2).to_string())
    print("\nper-source rows with >=1 future target:")
    for s in SOURCES:
        print(f"  {s:14s} {int((df[f'target_{s}'].map(len) > 0).sum()):>9,d}")
    print("\nallocation count distribution per intent (how many queries it emits):")
    for s in SOURCES:
        vc = df[f"alloc_{s}"].value_counts().sort_index().to_dict()
        print(f"  {s:14s} {vc}")
    total_q = sum(df[f"alloc_{s}"] for s in SOURCES)
    print(f"\ntotal queries per row: mean {total_q.mean():.2f}, "
          f"min {int(total_q.min())}, max {int(total_q.max())}")
    print(f"SESSION non-empty: {(df['n_session']>0).mean():.1%} | "
          f"CONTEXT non-empty: {(df['context_text'].fillna('').str.len()>0).mean():.1%}")
    if have_profiles:
        ne = (df["profile_nl"].fillna("").str.len() > 0)
        print(f"PROFILE non-empty: {ne.mean():.1%}")
    print("=" * 72)


if __name__ == "__main__":
    main()
