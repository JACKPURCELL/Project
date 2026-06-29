"""Step 3-LLM — generate internal retrieval-query pseudo-labels with Bedrock (Sonnet 4.6).

ONE call per moment produces ALL FOUR intents x THREE div levels (high broad / medium / low
focused). Entities (team/event/person names) are allowed in a query ONLY when they appear
in the material we feed the model — which comes from the reader's PROFILE (long-term interests)
or the CONTEXT burst list (current events). We NEVER feed the target or SESSION headlines, so
div=low can be specific (e.g. name a current event) without copying the answer (anti
reward-hacking; see reports/sft_design_decisions.md).

Resumable + backed up:
  - source of truth = append-only jsonl (cache_jsonl); each line flushed immediately.
  - resume: rows with status "ok" are skipped by qid on re-run; "error" rows re-tried.
  - rolling .bak snapshot every `backup_every_moments` moments (overwrites a single .bak).
  - qid = "q_<impression_id>" (string, prefixed). user_id + impression_id stored explicitly.
  - gen_version stored per row so a prompt change can be told apart on resume.

Derived views (exported after generation, from status-ok rows only):
  1. by-user JSON list  (llm_queries_by_user.json)
  2. by-source jsonl x4 (llm_queries_<source>.jsonl)

Run:
  python src/gen_llm_queries.py                 # sample (test config) + generate + export
  python src/gen_llm_queries.py --limit 20      # tiny smoke test
  python src/gen_llm_queries.py --export-only    # just rebuild the two views from cache
  python src/gen_llm_queries.py --retry-errors   # also re-attempt rows previously marked error
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import DIVS, SOURCES, load_config, load_news_lookups, ppath, top_categories  # noqa: E402

DIV_KEYS = DIVS  # ["high", "medium", "low"]

SYSTEM_PROMPT = """You generate INTERNAL RETRIEVAL QUERIES for a NEWS recommendation system.
These queries are NOT shown to users. They are strings used by BM25 / dense / hybrid retrievers
to match news documents rendered as: category + subcategory + title + abstract + entity labels.

You serve FOUR coexisting intents at once for one reader at one moment:
  - personalized : content matching the reader's long-standing taste.
  - exploratory  : content OUTSIDE their usual topics, to broaden them.
  - trending     : what is broadly popular right now.
  - zeitgeist    : major real-world events happening right now.

For EACH intent, produce THREE queries at increasing specificity, set by a diversity level div:
  div=high   BROAD   — top-level categories and broad keywords; a wide net.
  div=medium MEDIUM  — sub-topic level, durable entities, and related terms.
  div=low    FOCUSED — dense useful retrieval string: specific entities, event/theme terms,
                       category/subcategory words, and durable keywords.

Rules:
- Each query: 6-40 tokens, no surrounding quotes. It may be a keyword/entity/category string,
  a long information-rich phrase, or a natural-language fragment.
- You MAY name specific entities (people, teams, places, events, products) ONLY if they appear in the material provided for that intent. NEVER invent names not given. NEVER use clicked/headline text.
- div=low should be the most specific — use the concrete entities from the material when given; if none are given for that intent, make it a specific sub-topic instead.
- Exploratory points AWAY from the usual categories; never reuse them.
- Keep the three div levels distinct, and the four intents distinct from each other.
- Output ONLY valid JSON, exactly this shape, nothing else:
  {"personalized":{"high":"...","medium":"...","low":"..."},"exploratory":{"high":"...","medium":"...","low":"..."},"trending":{"high":"...","medium":"...","low":"..."},"zeitgeist":{"high":"...","medium":"...","low":"..."}}"""


def subcat_phrase(sub: str) -> str:
    return sub.replace("_", " ").replace("-", " ") if sub else ""


def parse_context(context_text: str):
    """Pull trending category names and zeitgeist burst-entity labels out of CONTEXT text."""
    trending_cats, burst = [], []
    if not context_text:
        return trending_cats, burst
    for line in context_text.split("\n"):
        low = line.lower()
        if low.startswith("trending"):
            # 'Top trending categories: finance (5), sports (5), ...'
            seg = line.split(":", 1)[-1]
            for part in seg.split(";")[0].split(","):
                name = part.split("(")[0].strip()
                if name and len(name) < 30:
                    trending_cats.append(name)
        elif low.startswith("zeitgeist"):
            # 'Burst events/entities today: Dallas Cowboys (53 stories, 3.8x); ...'
            seg = line.split(":", 1)[-1]
            for part in seg.split(";"):
                name = part.split("(")[0].strip()
                if name and len(name) < 40:
                    burst.append(name)
    return trending_cats, burst


def build_user_prompt(row, lk, cfg_llm) -> str:
    cat_of, sub_of, title_of = lk["cat_of"], lk["sub_of"], lk["title_of"]
    prof_hist = list(row["profile_history"])
    # Personalized material: top categories + sub-topics + recurring specific interests.
    p_cats = top_categories(prof_hist, cat_of, 3)
    sub_counter = Counter(sub_of.get(n) for n in prof_hist if sub_of.get(n))
    p_subs = [subcat_phrase(s) for s, _ in sub_counter.most_common(4) if s]
    # "recurring specific interests" = title entities are off-limits; use the most frequent
    # SUBCATEGORIES rendered specifically (still profile-derived, not target). Keep it to topics.
    p_specific = p_subs[: int(cfg_llm["max_profile_entities"])]

    # Exploratory: novel sub-topics = target's categories not in profile top-5 (the novel ones).
    prof_top5 = set(top_categories(prof_hist, cat_of, 5))
    nov = [c for c in top_categories(list(row["target_exploratory"]), cat_of, 4) if c not in prof_top5]
    nov_subs = [subcat_phrase(sub_of.get(n)) for n in list(row["target_exploratory"])
                if sub_of.get(n) and cat_of.get(n) not in prof_top5][:4]

    trending_cats, burst = parse_context(row.get("context_text", "") or "")
    burst = burst[: int(cfg_llm["max_context_entities"])]
    # zeitgeist categories (from its targets' categories — category level only, names come from burst)
    z_cats = top_categories(list(row["target_zeitgeist"]), cat_of, 3)

    prof_text = (row.get("profile_nl") or "").strip() or "A general news reader."

    lines = [f"READER PROFILE (long-term taste):\n{prof_text}", "",
             "Material per intent (use ONLY this; never use clicked headlines):", ""]
    lines.append("[Personalized]")
    lines.append(f"  top categories: {', '.join(p_cats) or 'general news'}")
    if p_subs:
        lines.append(f"  sub-topics: {', '.join(p_subs)}")
    if p_specific:
        lines.append(f"  recurring specific interests (from history): {', '.join(p_specific)}")
    lines.append("")
    lines.append(f"[Exploratory]  (reader's usual = {', '.join(top_categories(prof_hist, cat_of, 3)) or 'n/a'} — point AWAY from these)")
    lines.append(f"  novel areas to explore: {', '.join(nov_subs or nov) or 'lifestyle, health, travel'}")
    lines.append("")
    lines.append("[Trending]  (globally popular categories right now)")
    lines.append(f"  {', '.join(trending_cats) or 'news, sports, finance'}")
    lines.append("")
    lines.append("[Zeitgeist]  (major events happening now, from the global news signal)")
    lines.append(f"  categories: {', '.join(z_cats) or 'news'}")
    if burst:
        lines.append(f"  burst events/entities: {', '.join(burst)}")
    lines.append("")
    lines.append("Generate the JSON now.")
    return "\n".join(lines)


def valid_queries(obj) -> bool:
    if not isinstance(obj, dict):
        return False
    for s in SOURCES:
        d = obj.get(s)
        if not isinstance(d, dict):
            return False
        for k in DIV_KEYS:
            v = d.get(k)
            if not isinstance(v, str) or len(v.split()) < 3:
                return False
    return True


def call_bedrock(client, model_id, system, user, max_tokens, temperature, max_retries=6):
    delay = 2.0
    last = None
    for _ in range(max_retries):
        try:
            r = client.converse(
                modelId=model_id,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
            )
            return r["output"]["message"]["content"][0]["text"], r.get("usage", {})
        except Exception as e:  # noqa: BLE001
            last = e
            name = type(e).__name__
            if any(x in name for x in ("Throttl", "TooManyRequests", "ServiceUnavailable", "Timeout")):
                time.sleep(delay); delay = min(delay * 2, 30.0); continue
            raise
    raise RuntimeError(f"bedrock failed after retries: {last}")


def extract_json(text: str):
    """Pull the JSON object out of the model text (handles ```json fences / stray prose)."""
    if not text:
        return None
    t = text.strip()
    if "```" in t:
        # take the largest brace span
        t = t[t.find("{"): t.rfind("}") + 1]
    else:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            t = t[a:b + 1]
    try:
        return json.loads(t)
    except Exception:  # noqa: BLE001
        return None


# ---------- sampling ----------

def sample_moments(df, cfg_llm, rng):
    """Sample moments to roughly hit per-source floors, preferring profiled users + conflict mix."""
    per = cfg_llm["test_per_source"]
    prefer = bool(cfg_llm.get("prefer_profiled", True))
    pool = df
    if prefer:
        profiled = df[df["profile_nl"].fillna("").str.len() > 0]
        if len(profiled) >= max(per.values()):
            pool = profiled
        else:
            print(f"  note: only {len(profiled):,} profiled moments (<{max(per.values())}); "
                  f"using all moments, profiled first.")
            pool = pd.concat([profiled, df.drop(profiled.index)])
    chosen = {}
    # greedily pick moments that have the target of the still-needed sources
    need = dict(per)
    order = pool.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).itertuples(index=False)
    chosen_idx = {}
    for r in order:
        if all(v <= 0 for v in need.values()):
            break
        helps = [s for s in SOURCES if need.get(s, 0) > 0 and len(getattr(r, f"target_{s}")) > 0]
        if not helps:
            continue
        chosen_idx[r.impression_id] = r
        for s in helps:
            need[s] -= 1
    moments = list(chosen_idx.values())
    return moments, need


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="cap #moments this run (smoke test)")
    ap.add_argument("--export-only", action="store_true", help="rebuild derived views from cache, no gen")
    ap.add_argument("--retry-errors", action="store_true", help="also re-attempt rows marked error")
    args = ap.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    cfg_llm = cfg["llm_query"]
    llm = cfg["llm"]
    rng = np.random.default_rng(int(cfg["seed"]))

    cache_path = ppath(cfg_llm["cache_jsonl"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    bak_path = cache_path.with_suffix(".jsonl.bak")
    gen_version = cfg_llm["gen_version"]

    # ---- read existing cache (resume) ----
    done_ok, done_err = set(), set()
    rows_cache = []
    if cache_path.exists():
        with open(cache_path) as f:
            for line in f:
                try:
                    o = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                rows_cache.append(o)
                if o.get("gen_version") != gen_version:
                    continue
                if o.get("status") == "ok":
                    done_ok.add(o["qid"])
                elif o.get("status") == "error":
                    done_err.add(o["qid"])
        print(f"resume: {len(done_ok):,} ok, {len(done_err):,} error in cache (version {gen_version})")

    if not args.export_only:
        df = pd.read_parquet(ppath(paths["sft_conflict_samples_parquet"]))
        lk = load_news_lookups(pd.read_parquet(ppath(paths["news_meta_parquet"])))

        moments, need = sample_moments(df, cfg_llm, rng)
        if args.limit:
            moments = moments[:args.limit]
        # which qids still to do
        skip = set(done_ok)
        if not args.retry_errors:
            skip |= done_err
        todo = [r for r in moments if f"q_{r.impression_id}" not in skip]
        print(f"sampled {len(moments):,} moments; to generate this run: {len(todo):,} "
              f"(per-source shortfall: { {k:v for k,v in need.items() if v>0} or 'none'})")
        if todo:
            import boto3
            client = boto3.client("bedrock-runtime", region_name=llm["region"])
            lock = threading.Lock()
            stats = {"ok": 0, "err": 0, "in": 0, "out": 0, "since_bak": 0}
            t0 = time.time()
            fout = open(cache_path, "a")

            def work(r):
                qid = f"q_{r.impression_id}"
                user = build_user_prompt(r._asdict() if hasattr(r, "_asdict") else r, lk, cfg_llm)
                txt, usage = call_bedrock(client, llm["model_id"], SYSTEM_PROMPT, user,
                                          int(cfg_llm["max_tokens"]), float(cfg_llm["temperature"]))
                obj = extract_json(txt)
                rec = {"qid": qid, "impression_id": int(r.impression_id), "user_id": r.user_id,
                       "gen_version": gen_version, "model": llm["model_id"],
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
                if valid_queries(obj):
                    rec["status"] = "ok"; rec["queries"] = obj
                else:
                    rec["status"] = "error"; rec["err"] = "bad_json"
                rec["_in"] = usage.get("inputTokens", 0); rec["_out"] = usage.get("outputTokens", 0)
                return rec

            def write(rec):
                stats["in"] += rec.pop("_in", 0); stats["out"] += rec.pop("_out", 0)
                stats["ok" if rec["status"] == "ok" else "err"] += 1
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
                    stats["since_bak"] += 1
                    if stats["since_bak"] >= int(cfg_llm["backup_every_moments"]):
                        fout.flush(); os.fsync(fout.fileno())
                        shutil.copyfile(cache_path, bak_path)  # rolling, overwrite
                        stats["since_bak"] = 0

            try:
                with ThreadPoolExecutor(max_workers=int(cfg_llm["workers"])) as ex:
                    futs = {ex.submit(work, r): r for r in todo}
                    n = len(futs)
                    for i, fut in enumerate(as_completed(futs), 1):
                        try:
                            write(fut.result())
                        except Exception as e:  # noqa: BLE001
                            r = futs[fut]
                            write({"qid": f"q_{r.impression_id}", "impression_id": int(r.impression_id),
                                   "user_id": r.user_id, "gen_version": gen_version,
                                   "model": llm["model_id"], "status": "error",
                                   "err": f"{type(e).__name__}", "_in": 0, "_out": 0})
                        if i % 25 == 0 or i == n:
                            rate = i / max(1e-9, time.time() - t0)
                            print(f"  {i:,}/{n:,} ok={stats['ok']:,} err={stats['err']:,} "
                                  f"{rate:.1f}/s tok in/out={stats['in']:,}/{stats['out']:,}")
            finally:
                fout.flush(); os.fsync(fout.fileno()); fout.close()
                shutil.copyfile(cache_path, bak_path)
            dt = time.time() - t0
            print(f"\ngen done {dt/60:.1f}min ok={stats['ok']:,} err={stats['err']:,} "
                  f"tok in={stats['in']:,} out={stats['out']:,}")

    # ---- export derived views (status-ok, current version) ----
    rows = []
    if cache_path.exists():
        with open(cache_path) as f:
            for line in f:
                try:
                    o = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if o.get("status") == "ok" and o.get("gen_version") == gen_version:
                    rows.append(o)
    # dedupe by qid keep last
    by_qid = {o["qid"]: o for o in rows}
    rows = list(by_qid.values())
    print(f"\nexporting {len(rows):,} ok moments to derived views...")

    # view 1: by user
    by_user = {}
    for o in rows:
        by_user.setdefault(o["user_id"], []).append(
            {"impression_id": o["impression_id"], "qid": o["qid"], "queries": o["queries"]})
    by_user_list = [{"user_id": u, "moments": ms} for u, ms in by_user.items()]
    with open(ppath(cfg_llm["by_user_json"]), "w") as f:
        json.dump(by_user_list, f, ensure_ascii=False, indent=0)
    print(f"  by-user: {len(by_user_list):,} users -> {cfg_llm['by_user_json']}")

    # view 2: by source (4 files)
    pref = cfg_llm["by_source_prefix"]
    for s in SOURCES:
        out = ppath(f"{pref}{s}.jsonl")
        with open(out, "w") as f:
            for o in rows:
                q = o["queries"][s]
                f.write(json.dumps({"qid": o["qid"], "impression_id": o["impression_id"],
                                    "user_id": o["user_id"], "source": s,
                                    **{d: q[d] for d in DIV_KEYS}},
                                   ensure_ascii=False) + "\n")
        print(f"  by-source: {out.name} ({len(rows):,} rows)")

    # quick sample print
    if rows:
        print("\n--- sample moment ---")
        ex = rows[0]
        print(f"qid={ex['qid']} user={ex['user_id']}")
        for s in SOURCES:
            q = ex["queries"][s]
            for d in DIV_KEYS:
                print(f"  {s if d == DIV_KEYS[0] else '':13s} {d}: {q[d]}")


if __name__ == "__main__":
    main()
