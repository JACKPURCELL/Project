"""SFT Step 5 — assemble the final JOINT (prompt, completion) training set.

Each kept joint row -> ONE training sample:
  prompt     = [PROFILE]/[SESSION]/[CONTEXT]/[INTENT: all four] (build_joint_prompt)
  completion = one labeled query per intent (build_joint_completion)

Every sample emits all four queries (the model must produce four each time). Per-intent recall
pass flags are recorded in metadata (validated only for target-bearing intents).

Sampling: target a total of per_source_target * 4 joint rows, enforcing conflict floors
(cold-start/shift) so the conflict situations aren't diluted. If short, keep all + report.

Output: data/processed/sft_train.jsonl + reports the final stats and one full sample.
Run: python src/assemble_sft.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    SOURCES,
    build_joint_completion_multi,
    build_joint_prompt,
    load_config,
    load_news_lookups,
    ppath,
    render_profile,
    render_session,
)


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    samp = cfg["sampling"]
    render_mode = cfg["profile"]["render"]
    rng = np.random.default_rng(int(cfg["seed"]))

    df = pd.read_parquet(ppath(paths["sft_filtered_parquet"]))
    news_meta = pd.read_parquet(ppath(paths["news_meta_parquet"]))
    lk = load_news_lookups(news_meta)
    title_of, cat_of = lk["title_of"], lk["cat_of"]

    # Joint target count = per_source_target * 4 (one joint row carries all four intents).
    total_target = int(samp["per_source_target"]) * 4
    min_cold = float(samp["min_coldstart_frac"])
    min_shift = float(samp["min_shift_frac"])

    print(f"Sampling joint rows (target {total_target:,}; floors cold>={min_cold:.0%}, shift>={min_shift:.0%})...")
    gap = 0
    if len(df) <= total_target:
        gap = total_target - len(df)
        final = df
    else:
        want_cold = int(round(total_target * min_cold))
        want_shift = int(round(total_target * min_shift))
        cold = df[df["sample_kind"] == "cold_start"]
        shift = df[df["sample_kind"] == "session_shift"]
        cont = df[df["sample_kind"] == "continuation"]
        rs = lambda: int(rng.integers(1 << 31))  # noqa: E731
        take_cold = cold.sample(n=min(want_cold, len(cold)), random_state=rs()) if len(cold) else cold
        take_shift = shift.sample(n=min(want_shift, len(shift)), random_state=rs()) if len(shift) else shift
        rest_n = total_target - len(take_cold) - len(take_shift)
        leftover = pd.concat([cont, cold.drop(take_cold.index, errors="ignore"),
                              shift.drop(take_shift.index, errors="ignore")])
        take_rest = leftover.sample(n=min(rest_n, len(leftover)), random_state=rs()) if rest_n > 0 else leftover.head(0)
        final = pd.concat([take_cold, take_shift, take_rest]).sample(frac=1.0, random_state=rs())

    print("Rendering joint prompts...")
    out_path = ppath(paths["sft_train_jsonl"])
    prompt_lens, n = [], 0
    with open(out_path, "w") as f:
        for r in final.itertuples(index=False):
            prof = {"interests": getattr(r, "profile_interests", []),
                    "profile_summary": getattr(r, "profile_summary", ""),
                    "profile_nl": getattr(r, "profile_nl", "")}
            profile_text = render_profile(prof, render_mode)
            session_text = render_session(list(r.session_items), title_of, cat_of)
            prompt = build_joint_prompt(profile_text, session_text, getattr(r, "context_text", ""), SOURCES)
            qbs = {s: list(getattr(r, f"queries_{s}")) for s in SOURCES}
            completion = build_joint_completion_multi(qbs, SOURCES)
            rec = {
                "prompt": prompt,
                "completion": completion,
                "sample_kind": getattr(r, "sample_kind", "continuation"),
                "user_id": r.user_id,
                "impression_id": int(r.impression_id),
                "n_queries": sum(len(qbs[s]) for s in SOURCES),
                "alloc": {s: len(qbs[s]) for s in SOURCES},
                # per-intent quality signal (validated only where a target existed)
                "intent_meta": {s: {
                    "has_target": bool(getattr(r, f"has_{s}", False)),
                    "recall": (None if pd.isna(getattr(r, f"recall_{s}", np.nan))
                               else float(getattr(r, f"recall_{s}"))),
                    "passed": bool(getattr(r, f"pass_{s}", False)),
                } for s in SOURCES},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            prompt_lens.append(len(prompt.split()))
            n += 1

    # ---- Report ----
    print("\n" + "=" * 72)
    print("STEP 5 — FINAL JOINT SFT SET")
    print("=" * 72)
    total_q = sum(final[f"queries_{s}"].map(len).sum() for s in SOURCES) if len(final) else 0
    print(f"written: {n:,} joint samples ({total_q:,} queries total, "
          f"mean {total_q/max(1,n):.2f}/sample) -> {out_path}")
    if gap:
        print(f"  SHORT by {gap:,} vs target {total_target:,} — kept all available")
    total = len(final)
    print("\nthree-class share:")
    for k in ["continuation", "session_shift", "cold_start"]:
        c = int((final["sample_kind"] == k).sum())
        print(f"  {k:14s} {c:>8,d}  ({c/total:6.2%})")

    print("\nper-intent: rows where that query is recall-validated (has target & passed):")
    for s in SOURCES:
        passed = int(final[f"pass_{s}"].sum()) if f"pass_{s}" in final else 0
        has = int(final[f"has_{s}"].sum()) if f"has_{s}" in final else 0
        print(f"  {s:14s} has-target {has:>8,d} | passed {passed:>8,d}")

    pl = pd.Series(prompt_lens)
    print("\nprompt length (words):")
    print(pl.describe(percentiles=[.5, .9, .95]).round(1).to_string())

    print("\n" + "-" * 72)
    print("ONE FULL JOINT SAMPLE:")
    print("-" * 72)
    with open(out_path) as f:
        ex = json.loads(f.readline())
    print(ex["prompt"])
    print("\n--> COMPLETION:")
    print(ex["completion"])
    print(f"\n(kind={ex['sample_kind']})")
    print("=" * 72)


if __name__ == "__main__":
    main()
