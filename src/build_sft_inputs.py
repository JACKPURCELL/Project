"""SFT Step 2 — construct JOINT input rows (one per user-moment).

Interface = JOINT (proposal): each row is one (user, impression) moment carrying the shared
PROFILE / SESSION / CONTEXT, plus the per-source target lists (so later steps can build one
query per intent and recall-filter the intents that have a real target).

Fields per row:
  PROFILE  — the user's LLM-summarized profile (Step 0), session items excluded from its history.
  SESSION  — last <=N history clicks (optionally windowed by first_seen).
  CONTEXT  — TRENDING (hour bucket) + ZEITGEIST (day bucket) merged (both per-time signals,
             since a joint sample serves all intents at once).
  target_<source> — the held-out target news for each source at this moment (may be empty).

Output: data/processed/sft_inputs.parquet (one row per impression with >=1 target in any source).
Run: python src/build_sft_inputs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    SOURCES,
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

    print("Loading inputs...")
    targets = pd.read_parquet(ppath(paths["targets_parquet"]))
    behaviors = pd.read_parquet(ppath(paths["behaviors_parquet"])).drop_duplicates("user_id")
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    first_seen = pd.read_parquet(ppath(paths["news_first_seen_parquet"]))
    trending_ctx = pd.read_parquet(ppath(paths["trending_context_parquet"]))
    zeitgeist_ctx = pd.read_parquet(ppath(paths["zeitgeist_context_parquet"]))

    profiles_path = ppath(paths["user_profiles_parquet"])
    have_profiles = profiles_path.exists()
    if have_profiles:
        profiles = pd.read_parquet(profiles_path).drop_duplicates("user_id")
        prof_by_user = profiles.set_index("user_id").to_dict("index")
        print(f"  profiles: {len(profiles):,} users")
    else:
        prof_by_user = {}
        print("  !! user_profiles.parquet not found — PROFILE fields empty (run build_profiles.py).")

    first_seen_of = dict(zip(first_seen["news_id"], pd.to_datetime(first_seen["first_seen_time"])))
    hist_of = dict(zip(behaviors["user_id"], behaviors["history"].map(parse_history)))

    tr = trending_ctx[~trending_ctx["is_empty"]]
    trending_by_hour = dict(zip(pd.to_datetime(tr["hour_bucket"]), tr["context_text"]))
    zg = zeitgeist_ctx[~zeitgeist_ctx["is_empty"]]
    zeitgeist_by_day = dict(zip(pd.to_datetime(zg["day_bucket"]), zg["context_text"]))

    print("Building JOINT rows (one per impression)...")
    rows = []
    n = len(targets)
    log_every = max(1, n // 20)
    for i, r in enumerate(targets.itertuples(index=False)):
        if i % log_every == 0:
            print(f"  {i:,}/{n:,} ({100*i/n:.0f}%)")
        # need >=1 target in at least one source
        tg = {s: list(getattr(r, f"{s}_target")) for s in SOURCES}
        if not any(tg.values()):
            continue
        uid, t = r.user_id, r.time
        hist = hist_of.get(uid, [])
        session_items = build_session(hist, first_seen_of, t, cfg_session)
        session_set = set(session_items)
        profile_history = [h for h in hist if h not in session_set]

        prof = prof_by_user.get(uid, {})
        t_hour = pd.Timestamp(t).floor("h")
        t_day = pd.Timestamp(t).normalize()
        context_text = join_contexts(trending_by_hour.get(t_hour, ""),
                                     zeitgeist_by_day.get(t_day, ""))

        interests = prof.get("interests")
        rows.append({
            "impression_id": int(r.impression_id),
            "user_id": uid,
            "time": t,
            "session_items": session_items,
            "profile_history": profile_history,
            "n_profile_history": len(profile_history),
            "n_session": len(session_items),
            "profile_interests": [str(x) for x in (interests if interests is not None else [])],
            "profile_summary": prof.get("profile_summary") or "",
            "profile_nl": prof.get("profile_nl") or "",
            "context_text": context_text,
            "target_personalized": tg["personalized"],
            "target_exploratory": tg["exploratory"],
            "target_trending": tg["trending"],
            "target_zeitgeist": tg["zeitgeist"],
            "sample_kind": "continuation",
        })

    df = pd.DataFrame(rows)
    out = ppath(paths["sft_inputs_parquet"])
    df.to_parquet(out, index=False)

    # ---- Report ----
    print("\n" + "=" * 72)
    print("STEP 2 — JOINT INPUT ROWS")
    print("=" * 72)
    print(f"joint rows (one per user-moment): {len(df):,}")
    print(f"unique users: {df['user_id'].nunique():,}")
    print(f"saved -> {out}")

    print("\nintents present per row (#sources with >=1 target):")
    present = sum((df[f"target_{s}"].map(len) > 0).astype(int) for s in SOURCES)
    for k in range(1, 5):
        c = int((present == k).sum())
        print(f"  {k} intents: {c:>9,d} ({c/len(df):5.1%})")

    print("\nper-source rows with a real target:")
    for s in SOURCES:
        c = int((df[f"target_{s}"].map(len) > 0).sum())
        print(f"  {s:14s} {c:>9,d}")

    print("\nPROFILE history length (#items, session removed):")
    print(df["n_profile_history"].describe(percentiles=[.5, .9, .95]).round(2).to_string())
    print(f"\nSESSION non-empty: {(df['n_session'] > 0).mean():.1%}  (avg len {df['n_session'].mean():.2f})")
    print(f"CONTEXT non-empty: {(df['context_text'].fillna('').str.len() > 0).mean():.1%}")
    if have_profiles:
        ne = (df["profile_nl"].fillna("").str.len() > 0) | (df["profile_summary"].fillna("").str.len() > 0)
        print(f"PROFILE non-empty: {ne.mean():.1%}")
    print("=" * 72)


if __name__ == "__main__":
    main()
