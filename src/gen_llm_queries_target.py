"""Step 3-LLM (ALT) — TARGET-based teacher: generate queries FROM the next-5 clicked news.

This is the *distillation* generator. Unlike `gen_llm_queries.py` (which feeds the teacher only
input-side material — PROFILE / CONTEXT — and never the answer), here the teacher SEES the
answer: for one moment we feed ONLY the reader's next-5 clicked articles, each tagged with the
intent(s) it qualified for (a single article may serve several intents). The teacher writes, per
article, three retrieval queries at increasing specificity (div 0.8 / 0.5 / 0.2) that would
surface that KIND of news. No PROFILE, no SESSION, no CONTEXT is given.

Why this is legitimate: in distillation the teacher is allowed to look at the gold label; it is a
strong pseudo-labeller, not the deployed policy. The STUDENT still sees only PROFILE/SESSION/
CONTEXT at train/eval time and never the target — so "student approaches oracle" stays a real
claim, while "teacher approaches oracle" becomes a distillation-signal statement, not a no-peek
one. (Contrast: `gen_llm_queries.py` is the no-peek teacher. Keep both; switch via which cache
the assembler reads.)

Key property (by construction): a query is produced for an intent ONLY when next-5 contains a
click tagged that intent. There is NO floor-of-1 here — a moment with no zeitgeist click yields
no zeitgeist query. #queries per intent ≈ #clicked news tagged that intent (the dynamic
allocation the design doc wanted, realised directly from the data).

Anti-trivial-copy: the teacher may use the article's topic/entities (it sees them) but must write
a generalizable "kind of news" query — NEVER paste the headline. A verbatim-title query is
unlearnable anyway (the student never sees titles), so this keeps the signal learnable.

Resumable + backed up (same machinery as gen_llm_queries.py):
  - source of truth = append-only jsonl (cache_jsonl); each line flushed immediately.
  - resume: rows with status "ok" skipped by qid; "error" rows re-tried with --retry-errors.
  - rolling .bak snapshot every `backup_every_moments` moments.
  - qid = "qt_<impression_id>" (the 't' marks the target-based generator; never collides with
    gen_llm_queries.py's "q_<impression_id>").

Sampling reuses the llm_query knobs (test_per_source / prefer_profiled) via gen_llm_queries.
sample_moments, so BOTH generators cover the SAME moments and are head-to-head comparable.

Run:
  python src/gen_llm_queries_target.py                # sample + generate + export
  python src/gen_llm_queries_target.py --limit 20     # tiny smoke test
  python src/gen_llm_queries_target.py --export-only   # rebuild derived views from cache
  python src/gen_llm_queries_target.py --retry-errors  # also re-attempt rows marked error
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import DIVS, SOURCES, canon_div, load_config, load_news_lookups, ppath  # noqa: E402
# Reuse the Bedrock client wrapper, JSON extractor, and (crucially) the SAME moment sampler.
from gen_llm_queries import call_bedrock, extract_json, sample_moments  # noqa: E402

DIV_KEYS = DIVS  # ["high", "medium", "low"]
INTENT_GLOSS = {
    "personalized": "matches the reader's long-standing taste",
    "exploratory": "OUTSIDE the reader's usual topics (broadening)",
    "trending": "broadly popular right now",
    "zeitgeist": "a major real-world event happening now",
}

SYSTEM_PROMPT = """You generate natural-language SEARCH QUERIES for a NEWS recommendation system. A query is what a READER would type to find the KIND of news they want next — it is NOT a description or restatement of any single article.

You are shown the articles a reader clicked next (title + category, for grounding). For EACH article, write THREE queries a reader with that interest would issue, at increasing specificity:
  div=high   BROAD   — the broad interest area (category level); a wide net over many sibling stories.
  div=medium MEDIUM  — a specific sub-topic / recurring theme.
  div=low    FOCUSED — the most specific STANDING interest this article reflects (a reusable interest,
                       NOT this one event): a league/team/athlete, a brand/product line, a destination,
                       a show/celebrity, or — for a one-off hard-news incident — the recurring THEME.

Specificity is category-dependent — let the article's category decide what a reader's reusable
"specific interest" looks like (these cover MIND's main categories; for any not listed, follow the
same principle: the durable interest a reader RE-searches, never the one-off event):
  - sports               -> a league / team / athlete the fan follows ("Cleveland Browns game coverage").
  - travel               -> a destination or deal type ("budget airline fare sales").
  - finance / autos      -> a company, sector, brand, or product line.
  - music                -> an artist, band, or genre ("new indie rock releases").
  - tv / movies / entertainment -> a show, franchise, celebrity, or genre.
  - foodanddrink         -> a cuisine, dish, diet, or recipe type ("easy instant-pot weeknight dinners").
  - health               -> a condition, wellness topic, or fitness area ("type 2 diabetes diet tips") —
                            a standing health interest, NEVER a single study/report as if it were the answer.
  - lifestyle            -> the concrete sub-area (home & decor, relationships, beauty, parenting,
                            royals/celebrity gossip) — lifestyle is broad, so name the actual slice.
  - weather              -> a recurring hazard type or region ("California wildfire season updates"),
                            NOT one specific storm — unless the zeitgeist intent applies (then name it).
  - HARD NEWS (news / newsus / newsworld / politics) on a ONE-OFF event -> the recurring THEME/angle,
    NOT the incident. e.g. a car crashing into a building -> "dramatic vehicle accident stories", NOT
    "Porsche into NJ building killing two". A one-off incident is not a standing interest a reader re-searches.

Each article is tagged with the intent(s) it served (one article may serve several). Frame to the tag:
  - personalized : the reader's long-standing taste — write it as their durable interest.
  - exploratory  : OUTSIDE their usual topics — frame as "discover ..." / "explore ...".
  - trending     : broadly popular right now — frame as "what everyone is reading about ...".
  - zeitgeist    : a major current event — this intent (and ONLY this one) MAY name the concrete event,
                   phrased as a search ("latest on <event>"), because wanting that event IS the intent.
  (If an article has several tags, write one query that fits them all — usually the durable-interest framing.)

Rules:
- Each query 5-18 words, natural phrasing, no surrounding quotes.
- NEVER paste or paraphrase the headline — write what a reader would TYPE, not the article's summary.
- Name a concrete one-off event ONLY for the zeitgeist intent; otherwise name only DURABLE entities
  (teams / brands / people / shows / franchises) or use a theme.
- Keep the three div levels clearly distinct (broad -> medium -> focused).
- Output ONLY valid JSON: an object keyed by the article NUMBER I give you, each mapping to the
  three div queries. Exactly this shape, nothing else:
  {"1":{"high":"...","medium":"...","low":"..."},"2":{"high":"...","medium":"...","low":"..."}}"""


def collect_target_news(row, lk) -> list[dict]:
    """Union of the 4 next-5 target lists, each news carrying the intent(s) it was tagged with
    PLUS its title/category/subcategory (so they get persisted in the cache, not just looked up
    later). Order: first appearance across SOURCES (stable, deterministic). Untagged future clicks
    are excluded by construction (they have no intent bucket to file a query under)."""
    title_of, cat_of, sub_of = lk["title_of"], lk["cat_of"], lk["sub_of"]
    intents_of: dict = {}
    order: list = []
    for s in SOURCES:
        tgt = row.get(f"target_{s}")
        if tgt is None:
            continue
        for nid in list(tgt):
            if nid not in intents_of:
                intents_of[nid] = []
                order.append(nid)
            if s not in intents_of[nid]:
                intents_of[nid].append(s)
    return [{"news_id": nid, "intents": intents_of[nid],
             "title": str(title_of.get(nid, "") or "").strip(),
             "cat": cat_of.get(nid, ""), "sub": sub_of.get(nid, "") or ""}
            for nid in order]


def build_user_prompt(news_items: list[dict], lk, cfg_t) -> str:
    abs_of = lk["abstract_of"]
    nchar = int(cfg_t["abstract_chars"])
    lines = ["A reader clicked the following articles next. Write retrieval queries for EACH.", ""]
    for i, it in enumerate(news_items, 1):
        cat, sub = it["cat"] or "?", it["sub"]
        topic = f"{cat} / {sub.replace('_', ' ')}" if sub else cat
        intents = ", ".join(f"{s} ({INTENT_GLOSS[s]})" for s in it["intents"])
        title = it["title"]
        abstract = str(abs_of.get(it["news_id"], "") or "").strip().replace("\n", " ")
        if len(abstract) > nchar:
            abstract = abstract[:nchar].rstrip() + "..."
        lines.append(f"[{i}] intents: {intents}")
        lines.append(f"    topic: {topic}")
        if title:
            lines.append(f"    title: {title}")
        if abstract:
            lines.append(f"    abstract: {abstract}")
        lines.append("")
    lines.append("Generate the JSON now (one entry per article number, three div queries each).")
    return "\n".join(lines)


def valid_queries(obj, n: int) -> bool:
    if not isinstance(obj, dict):
        return False
    for i in range(1, n + 1):
        d = obj.get(str(i))
        if not isinstance(d, dict):
            return False
        for k in DIV_KEYS:
            v = d.get(k)
            if not isinstance(v, str) or len(v.split()) < 3:
                return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="cap #moments this run (smoke test)")
    ap.add_argument("--export-only", action="store_true", help="rebuild derived views from cache, no gen")
    ap.add_argument("--retry-errors", action="store_true", help="also re-attempt rows marked error")
    args = ap.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    cfg_llm = cfg["llm_query"]           # sampling knobs shared with the no-peek generator
    cfg_t = cfg["llm_query_target"]      # this generator's own cache / version / caps
    llm = cfg["llm"]
    rng = np.random.default_rng(int(cfg["seed"]))

    cache_path = ppath(cfg_t["cache_jsonl"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    bak_path = cache_path.with_suffix(".jsonl.bak")
    gen_version = cfg_t["gen_version"]

    # ---- read existing cache (resume) ----
    done_ok, done_err = set(), set()
    if cache_path.exists():
        with open(cache_path) as f:
            for line in f:
                try:
                    o = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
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

        # SAME sampler as gen_llm_queries -> SAME moments (comparable).
        moments, need = sample_moments(df, cfg_llm, rng)
        if args.limit:
            moments = moments[:args.limit]
        skip = set(done_ok)
        if not args.retry_errors:
            skip |= done_err
        todo = [r for r in moments if f"qt_{r.impression_id}" not in skip]
        print(f"sampled {len(moments):,} moments; to generate this run: {len(todo):,} "
              f"(per-source shortfall: { {k:v for k,v in need.items() if v>0} or 'none'})")

        if todo:
            import boto3
            client = boto3.client("bedrock-runtime", region_name=llm["region"])
            lock = threading.Lock()
            stats = {"ok": 0, "err": 0, "skip_empty": 0, "in": 0, "out": 0, "since_bak": 0}
            t0 = time.time()
            fout = open(cache_path, "a")

            def work(r):
                qid = f"qt_{r.impression_id}"
                row = r._asdict() if hasattr(r, "_asdict") else r
                news_items = collect_target_news(row, lk)
                rec = {"qid": qid, "impression_id": int(r.impression_id), "user_id": r.user_id,
                       "gen_version": gen_version, "model": llm["model_id"],
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "_in": 0, "_out": 0}
                if not news_items:
                    # no tagged next-5 click -> nothing to distil from this moment
                    rec["status"] = "error"; rec["err"] = "no_target_news"
                    return rec
                user = build_user_prompt(news_items, lk, cfg_t)
                txt, usage = call_bedrock(client, llm["model_id"], SYSTEM_PROMPT, user,
                                          int(cfg_t["max_tokens"]), float(cfg_t["temperature"]))
                obj = extract_json(txt)
                rec["_in"] = usage.get("inputTokens", 0); rec["_out"] = usage.get("outputTokens", 0)
                if valid_queries(obj, len(news_items)):
                    rec["status"] = "ok"
                    rec["news"] = [{"news_id": it["news_id"], "title": it["title"],
                                    "cat": it["cat"], "sub": it["sub"], "intents": it["intents"],
                                    **{k: obj[str(i)][k] for k in DIV_KEYS}}
                                   for i, it in enumerate(news_items, 1)]
                else:
                    rec["status"] = "error"; rec["err"] = "bad_json"
                return rec

            def write(rec):
                stats["in"] += rec.pop("_in", 0); stats["out"] += rec.pop("_out", 0)
                if rec["status"] == "ok":
                    stats["ok"] += 1
                else:
                    stats["err"] += 1
                    if rec.get("err") == "no_target_news":
                        stats["skip_empty"] += 1
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
                    stats["since_bak"] += 1
                    if stats["since_bak"] >= int(cfg_t["backup_every_moments"]):
                        fout.flush(); os.fsync(fout.fileno())
                        shutil.copyfile(cache_path, bak_path)
                        stats["since_bak"] = 0

            from concurrent.futures import ThreadPoolExecutor, as_completed
            try:
                with ThreadPoolExecutor(max_workers=int(cfg_t["workers"])) as ex:
                    futs = {ex.submit(work, r): r for r in todo}
                    n = len(futs)
                    for i, fut in enumerate(as_completed(futs), 1):
                        try:
                            write(fut.result())
                        except Exception as e:  # noqa: BLE001
                            r = futs[fut]
                            write({"qid": f"qt_{r.impression_id}", "impression_id": int(r.impression_id),
                                   "user_id": r.user_id, "gen_version": gen_version,
                                   "model": llm["model_id"], "status": "error",
                                   "err": f"{type(e).__name__}", "_in": 0, "_out": 0})
                        if i % 25 == 0 or i == n:
                            rate = i / max(1e-9, time.time() - t0)
                            print(f"  {i:,}/{n:,} ok={stats['ok']:,} err={stats['err']:,} "
                                  f"(empty={stats['skip_empty']:,}) {rate:.1f}/s "
                                  f"tok in/out={stats['in']:,}/{stats['out']:,}")
            finally:
                fout.flush(); os.fsync(fout.fileno()); fout.close()
                shutil.copyfile(cache_path, bak_path)
            dt = time.time() - t0
            print(f"\ngen done {dt/60:.1f}min ok={stats['ok']:,} err={stats['err']:,} "
                  f"(empty-target={stats['skip_empty']:,}) tok in={stats['in']:,} out={stats['out']:,}")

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
    by_qid = {o["qid"]: o for o in rows}     # dedupe by qid, keep last
    rows = list(by_qid.values())
    print(f"\nexporting {len(rows):,} ok moments to derived views...")

    # view 1: by user (full per-news structure preserved)
    by_user = {}
    for o in rows:
        by_user.setdefault(o["user_id"], []).append(
            {"impression_id": o["impression_id"], "qid": o["qid"], "news": o["news"]})
    by_user_list = [{"user_id": u, "moments": ms} for u, ms in by_user.items()]
    with open(ppath(cfg_t["by_user_json"]), "w") as f:
        json.dump(by_user_list, f, ensure_ascii=False, indent=0)
    print(f"  by-user: {len(by_user_list):,} users -> {cfg_t['by_user_json']}")

    # view 2: by source (4 files) — one row per (news tagged that source). A news with N intents
    # appears in N files. This is the per-intent, multi-query-per-moment training/eval signal.
    pref = cfg_t["by_source_prefix"]
    per_src_rows = {s: 0 for s in SOURCES}
    per_src_moments = {s: set() for s in SOURCES}
    for s in SOURCES:
        out = ppath(f"{pref}{s}.jsonl")
        with open(out, "w") as f:
            for o in rows:
                for nw in o["news"]:
                    if s not in nw["intents"]:
                        continue
                    f.write(json.dumps({"qid": o["qid"], "impression_id": o["impression_id"],
                                        "user_id": o["user_id"], "source": s,
                                        "news_id": nw["news_id"], "title": nw.get("title", ""),
                                        **{d: nw[d] for d in DIV_KEYS}},
                                       ensure_ascii=False) + "\n")
                    per_src_rows[s] += 1
                    per_src_moments[s].add(o["impression_id"])
        print(f"  by-source: {out.name} ({per_src_rows[s]:,} queries from "
              f"{len(per_src_moments[s]):,} moments)")

    # coverage: how many of the ok moments produced a query for each intent (NO floor here)
    if rows:
        n = len(rows)
        print("\nper-intent coverage (moments with >=1 query / total ok moments):")
        for s in SOURCES:
            c = len(per_src_moments[s])
            print(f"  {s:13s} {c:>6,}/{n:,}  ({c/n:6.1%})  "
                  f"{per_src_rows[s]/max(1,c):.2f} queries/moment when present")

        print("\n--- sample moment ---")
        ex = rows[0]
        print(f"qid={ex['qid']} user={ex['user_id']}  ({len(ex['news'])} clicked news)")
        for nw in ex["news"]:
            print(f"  {nw['news_id']} [{', '.join(nw['intents'])}]")
            for k in DIV_KEYS:
                print(f"      div {k}: {nw[k]}")


if __name__ == "__main__":
    main()
