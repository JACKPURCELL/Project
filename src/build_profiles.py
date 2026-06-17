"""Pre-generate a summarized PROFILE per user via AWS Bedrock (Sonnet 4.6).

Context: the user overrode the locked "PROFILE = raw history" decision (see project
memory). PROFILE is now an LLM summary of the user's click history, produced in BOTH
formats in a single call:
    INTERESTS: <comma-separated topic tags>
    SUMMARY:   <one sentence>
    PROFILE:   <~80-word natural-language paragraph>

History is STATIC per user in MIND-small (every user has exactly one history string),
so this is a one-time ~50K-user job. Output is cached to a jsonl (resumable): re-running
skips users already done. Final consolidation writes user_profiles.parquet.

Empty-history users (cold-start, ~2%) get empty profile fields and are NOT sent to the LLM.

LLM access: Bedrock model us.anthropic.claude-sonnet-4-6, bearer-token auth via
AWS_BEARER_TOKEN_BEDROCK (already in env). region us-east-1.

Run:
    python src/build_profiles.py --limit 200          # pilot
    python src/build_profiles.py                       # full 50K
    python src/build_profiles.py --consolidate-only    # jsonl -> parquet only
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "us.anthropic.claude-sonnet-4-6"
REGION = "us-east-1"

SYSTEM_PROMPT = (
    "You profile a news reader from their click history. "
    "Output EXACTLY three sections, each on its own line, in this format:\n"
    "INTERESTS: <comma-separated topic tags, most to least prominent>\n"
    "SUMMARY: <one sentence>\n"
    "PROFILE: <a single natural-language paragraph of about 70-90 words describing "
    "dominant topics, secondary interests, and reading pattern>\n"
    "Use ONLY what the history shows; do not invent facts. "
    "Do not output anything other than these three sections."
)

_SECTION_RE = re.compile(
    r"INTERESTS:\s*(?P<interests>.*?)\s*"
    r"SUMMARY:\s*(?P<summary>.*?)\s*"
    r"PROFILE:\s*(?P<profile>.*)\s*",
    re.DOTALL | re.IGNORECASE,
)


def load_config() -> dict:
    with open(PROJECT_ROOT / "config_sft.yaml") as f:
        return yaml.safe_load(f)


def p(rel: str) -> Path:
    return PROJECT_ROOT / rel


def render_history(hist_ids: list[str], title_of, cat_of, sub_of, cap: int) -> str:
    """Render the most-recent `cap` history items as '[cat/sub] title' lines."""
    items = hist_ids[-cap:]  # most recent
    lines = []
    for nid in items:
        t = title_of.get(nid)
        if not t:
            continue
        lines.append(f"- [{cat_of.get(nid, '?')}/{sub_of.get(nid, '?')}] {t}")
    return "\n".join(lines)


def parse_response(text: str) -> dict:
    """Parse the three-section response. Robust to missing sections."""
    m = _SECTION_RE.search(text or "")
    if not m:
        return {"interests": [], "profile_summary": "", "profile_nl": text.strip() if text else ""}
    interests_raw = m.group("interests").strip()
    interests = [x.strip() for x in interests_raw.split(",") if x.strip()]
    return {
        "interests": interests,
        "profile_summary": m.group("summary").strip(),
        "profile_nl": m.group("profile").strip(),
    }


def call_bedrock(client, system: str, user: str, max_tokens: int = 400,
                 max_retries: int = 6) -> tuple[str, dict]:
    """Single converse() call with exponential backoff on throttling/transient errors."""
    delay = 2.0
    last_err = None
    for attempt in range(max_retries):
        try:
            r = client.converse(
                modelId=MODEL_ID,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"maxTokens": max_tokens, "temperature": 0.2},
            )
            txt = r["output"]["message"]["content"][0]["text"]
            return txt, r.get("usage", {})
        except Exception as e:  # noqa: BLE001 — backoff on any transient Bedrock error
            last_err = e
            name = type(e).__name__
            if "Throttl" in name or "TooManyRequests" in name or "ServiceUnavailable" in name \
               or "Timeout" in name or "ModelTimeout" in name:
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
                continue
            # Non-retryable: re-raise
            raise
    raise RuntimeError(f"Bedrock failed after {max_retries} retries: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="process at most N users (0 = all)")
    ap.add_argument("--workers", type=int, default=16, help="concurrent Bedrock calls")
    ap.add_argument("--consolidate-only", action="store_true", help="jsonl -> parquet only")
    args = ap.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    cap = int((cfg.get("profile") or {}).get("summarize_max_items", 50))

    cache_dir = p(paths["processed_dir"]) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = cache_dir / "user_profiles.jsonl"
    out_parquet = p(paths["processed_dir"]) / "user_profiles.parquet"

    # ---- Load static per-user history ----
    beh = pd.read_parquet(p(paths["behaviors_parquet"])).drop_duplicates("user_id")
    nm = pd.read_parquet(p(paths["news_meta_parquet"]))
    title_of = dict(zip(nm.news_id, nm.title))
    cat_of = dict(zip(nm.news_id, nm.category))
    sub_of = dict(zip(nm.news_id, nm.subcategory))

    beh["hist_ids"] = beh["history"].fillna("").map(lambda s: s.split() if s else [])

    # ---- Resume: which users already done? ----
    done: set[str] = set()
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["user_id"])
                except Exception:  # noqa: BLE001
                    continue
        print(f"resume: {len(done):,} users already in {jsonl_path.name}")

    if not args.consolidate_only:
        # Users that need an LLM call: non-empty history, not already done.
        todo = beh[(beh["hist_ids"].map(len) > 0) & (~beh["user_id"].isin(done))]
        if args.limit:
            todo = todo.head(args.limit)
        print(f"users to summarize this run: {len(todo):,} "
              f"(cap={cap} recent items; workers={args.workers})")

        import boto3
        client = boto3.client("bedrock-runtime", region_name=REGION)

        write_lock = threading.Lock()
        stats = {"ok": 0, "fail": 0, "in_tok": 0, "out_tok": 0}
        t0 = time.time()

        def work(uid: str, hist_ids: list[str]) -> dict:
            rendered = render_history(hist_ids, title_of, cat_of, sub_of, cap)
            txt, usage = call_bedrock(
                client, SYSTEM_PROMPT,
                f"Click history (most recent last):\n{rendered}",
            )
            parsed = parse_response(txt)
            return {
                "user_id": uid,
                "n_history": len(hist_ids),
                "n_history_rendered": min(len(hist_ids), cap),
                **parsed,
                "_in_tok": usage.get("inputTokens", 0),
                "_out_tok": usage.get("outputTokens", 0),
            }

        fout = open(jsonl_path, "a")
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {
                    ex.submit(work, r.user_id, r.hist_ids): r.user_id
                    for r in todo.itertuples(index=False)
                }
                n_total = len(futs)
                for i, fut in enumerate(as_completed(futs), 1):
                    uid = futs[fut]
                    try:
                        rec = fut.result()
                        stats["ok"] += 1
                        stats["in_tok"] += rec.pop("_in_tok", 0)
                        stats["out_tok"] += rec.pop("_out_tok", 0)
                        with write_lock:
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                    except Exception as e:  # noqa: BLE001
                        stats["fail"] += 1
                        print(f"  FAIL user {uid}: {type(e).__name__}: {str(e)[:120]}")
                    if i % 50 == 0 or i == n_total:
                        rate = i / max(1e-9, time.time() - t0)
                        eta = (n_total - i) / max(1e-9, rate)
                        print(f"  {i:,}/{n_total:,}  ok={stats['ok']:,} fail={stats['fail']:,}  "
                              f"{rate:.1f}/s  ETA {eta/60:.1f}min  "
                              f"tok in/out={stats['in_tok']:,}/{stats['out_tok']:,}")
        finally:
            fout.close()

        dt = time.time() - t0
        print(f"\nrun done in {dt/60:.1f} min  ok={stats['ok']:,} fail={stats['fail']:,}")
        print(f"tokens: in={stats['in_tok']:,} out={stats['out_tok']:,}")
        if stats["ok"]:
            print(f"avg tokens/user: in={stats['in_tok']/stats['ok']:.0f} "
                  f"out={stats['out_tok']/stats['ok']:.0f}")
            n_remaining = int(((beh['hist_ids'].map(len) > 0)).sum()) - len(done) - stats["ok"]
            if n_remaining > 0:
                full_rate = stats["ok"] / max(1e-9, dt)
                print(f"extrapolate to remaining {n_remaining:,} non-empty users: "
                      f"~{n_remaining/full_rate/60:.0f} min at this rate; "
                      f"~{n_remaining*stats['in_tok']/stats['ok']:,.0f} in-tok, "
                      f"~{n_remaining*stats['out_tok']/stats['ok']:,.0f} out-tok")

    # ---- Consolidate jsonl -> parquet (include empty-history users) ----
    if not jsonl_path.exists():
        print("no jsonl to consolidate; nothing written.")
        return
    recs = []
    with open(jsonl_path) as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue
    prof = pd.DataFrame(recs).drop_duplicates("user_id", keep="last")

    # add empty-history users with blank profile (cold-start)
    empty_users = beh.loc[beh["hist_ids"].map(len) == 0, "user_id"]
    have = set(prof["user_id"])
    add = [
        {"user_id": u, "n_history": 0, "n_history_rendered": 0,
         "interests": [], "profile_summary": "", "profile_nl": ""}
        for u in empty_users if u not in have
    ]
    if add:
        prof = pd.concat([prof, pd.DataFrame(add)], ignore_index=True)

    prof.to_parquet(out_parquet, index=False)
    print(f"\nconsolidated {len(prof):,} user profiles -> {out_parquet}")
    n_nonempty = int((prof["profile_nl"].fillna("").str.len() > 0).sum())
    print(f"  non-empty profiles: {n_nonempty:,}  | empty (cold-start): {len(prof)-n_nonempty:,}")
    print(f"  coverage of 50K users: {len(prof)/50000:.1%}")


if __name__ == "__main__":
    main()
