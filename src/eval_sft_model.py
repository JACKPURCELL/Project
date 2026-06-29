"""Evaluate the SFT-trained model against teacher / floor / ceiling on HELD-OUT test users.

The SFT model (verl LoRA, merged to HF) generates ONE query per test row
(moment x intent x div) with vLLM (greedy). We then score those queries through the
EXACT same frozen-retriever recall protocol as src/eval_llm_queries.py, on the SAME 238 test
moments, against:
  - B3        : fair template (profile/context categories, never target) -- the floor.
  - SFT_d     : OUR trained model's query (the thing under test).
  - Teacher_d : the target-based Bedrock teacher (writes queries FROM the answer) = the CEILING
                SFT distils toward. (True ceiling under Protocol B, where it saw next-5; under
                Protocol A it wrote for next-5 not the current screen, so it can sit below Base.)
Chain: B3 floor -> Base 0-shot -> SFT -> Teacher (ceiling). No separate oracle: the old B4sub
(true-target sub-cats via template) was weaker than the target teacher and is dropped.
for d in {high, medium, low}, per source, both protocols, @ k in {1,3,5,10}.

Generation is cached to data/processed/cache/sft_queries_test.jsonl (resumable / skip regen).

Run: python src/eval_sft_model.py [--model PATH] [--ks 1,3,5,10] [--regen]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    SOURCES,
    bm25_scores,
    build_future_targets,
    build_news_doc_texts,
    canon_div,
    category_counter,
    context_categories,
    load_config,
    load_entity_labels,
    load_news_lookups,
    ppath,
    simple_tokenize,
    top_categories,
)
from eval_llm_queries import BGE, DIVS, b3_query_fair  # noqa: E402


def gen_sft_queries(model_path, test_df, out_path, max_len, regen, n_samples=5):
    """Generate N queries per test row (sampling) — the policy is trained multi-query per
    (intent,div), so eval must too. Returns gen[imp][src][div] = [q1,...,qN] (deduped).
    Cache to jsonl (list-valued)."""
    if out_path.exists() and not regen:
        gen = {}
        for line in open(out_path):
            o = json.loads(line)
            gen[o["impression_id"]] = o["queries"]
        if set(test_df.impression_id.unique()).issubset(set(gen)):
            print(f"reusing cached SFT queries: {out_path} ({len(gen):,} moments)")
            return gen
        print("cache incomplete -> regenerating")

    # HF generate (vLLM 0.11 is ABI-incompatible with transformers 5.12 in verl2).
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_path))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch.bfloat16,
                                                 device_map="cuda").eval()

    prompts, keys = [], []
    for r in test_df.itertuples(index=False):
        msgs = [{"role": m["role"], "content": m["content"]}
                for m in r.messages if m["role"] != "assistant"]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        keys.append((int(r.impression_id), r.source, r.div))

    print(f"HF sampling {n_samples}x{len(prompts):,} queries with {model_path} ...")
    samples, BS = [], 32
    for i in range(0, len(prompts), BS):
        batch = prompts[i:i + BS]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=96, do_sample=True,
                                 temperature=0.8, top_p=0.95,
                                 num_return_sequences=n_samples,
                                 pad_token_id=tok.pad_token_id)
        # out shape: (len(batch)*n_samples, seq); group every n_samples
        gen_len = enc["input_ids"].shape[1]
        for j in range(len(batch)):
            outs = []
            for k in range(n_samples):
                g = out[j * n_samples + k][gen_len:]
                q = tok.decode(g, skip_special_tokens=True).strip()
                q = q.splitlines()[0].strip() if q else ""
                if q and q not in outs:
                    outs.append(q)
            samples.append(outs)
        print(f"  {min(i + BS, len(prompts))}/{len(prompts)}", end="\r")
    print()

    gen = {}
    for (imp, s, d), qs in zip(keys, samples):
        gen.setdefault(imp, {}).setdefault(s, {})[d] = qs
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for imp, sd in gen.items():
            f.write(json.dumps({"impression_id": imp, "queries": sd}) + "\n")
    print(f"wrote {len(gen):,} moments -> {out_path}")
    return gen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/sft_qwen3_4b_lora/merged_hf")
    ap.add_argument("--base_model", default="Qwen/Qwen3-4B-Instruct-2507",
                    help="UNTRAINED base for the zero-shot control (same prompt/div as SFT)")
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--n_eval", type=int, default=5,
                    help="queries sampled per (intent,div); same N for all methods (fair union)")
    ap.add_argument("--regen", action="store_true", help="force regenerate SFT queries")
    args = ap.parse_args()
    cfg = load_config()
    rf = cfg["recall_filter"]
    ks = [int(x) for x in args.ks.split(",")]
    future_k = int(cfg["target"]["future_k"])

    # ---- test rows (held-out users) ----
    test = pd.read_parquet(ppath(cfg["sft_verl"]["test_parquet"]))
    imps = set(int(x) for x in test.impression_id.unique())
    print(f"test moments (held-out users): {len(imps):,}  |  users: {test.user_id.nunique()}")

    max_len = int(cfg["sft_verl"].get("max_length", 1280)) + 256
    N_EVAL = int(args.n_eval)   # queries per (intent,div); SAME N for teacher/SFT/base (fair union)
    # ---- SFT model queries (sample N; generate or reuse cache). _mq = multi-query cache. ----
    sft = gen_sft_queries(ppath(args.model), test,
                          ppath("data/processed/cache/sft_queries_test_mq.jsonl"),
                          max_len, args.regen, N_EVAL)
    # ---- BASE zero-shot control: UNTRAINED model, SAME prompt/div, SAME N. ----
    base = gen_sft_queries(args.base_model, test,
                           ppath("data/processed/cache/base_zeroshot_queries_test_mq.jsonl"),
                           max_len, args.regen, N_EVAL)

    # ---- teacher (Bedrock) queries for the SAME moments ----
    # Use the ACTIVE teacher (the one SFT distilled from), not always the input teacher.
    which = cfg.get("teacher_generator", "target")
    pref = cfg["llm_query_target" if which == "target" else "llm_query"]["by_source_prefix"]
    teach = {}  # imp -> {source -> {div -> [q, ...]}}  (target teacher can have >1 q/intent/div)
    for s in SOURCES:
        for line in open(ppath(f"{pref}{s}.jsonl")):
            o = json.loads(line)
            if o["impression_id"] in imps:
                d = teach.setdefault(o["impression_id"], {}).setdefault(s, {})
                for k in o:
                    if canon_div(k) in DIVS:
                        d.setdefault(canon_div(k), []).append(o[k])

    # ---- retrieval scaffolding (same as eval_llm_queries) ----
    targets = pd.read_parquet(ppath(cfg["paths"]["targets_parquet"]))
    beh = pd.read_parquet(ppath(cfg["paths"]["behaviors_parquet"]))
    nm = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"]))
    lk = load_news_lookups(nm)
    cat_of, sub_of = lk["cat_of"], lk["sub_of"]
    ids = nm.news_id.tolist()
    id2row = {n: i for i, n in enumerate(ids)}
    pool_of = dict(zip(beh.impression_id,
                       beh.impressions.map(lambda s: [t[:t.rfind("-")] for t in str(s).split()] if s else [])))
    fut = build_future_targets(targets, future_k)

    csamp = pd.read_parquet(ppath(cfg["paths"]["sft_conflict_samples_parquet"]))
    csamp = csamp[csamp.impression_id.isin(imps)].drop_duplicates("impression_id")
    csr = {}
    for r in csamp.itertuples(index=False):
        prof_cats = top_categories(list(r.profile_history), cat_of, 3)
        ctx_cats = context_categories(getattr(r, "context_text", "") or "", 3)
        prof_top5 = set(top_categories(list(r.profile_history), cat_of, 5))
        novel = [c for c in top_categories(list(r.target_exploratory), cat_of, 3) if c not in prof_top5]
        csr[r.impression_id] = {"profile_cats": prof_cats, "context_cats": ctx_cats, "novel_cats": novel}

    retrieval_cfg = cfg.get("retrieval", {})
    backend = retrieval_cfg.get("backend", "hybrid")
    if backend not in {"bge", "bm25", "hybrid"}:
        raise ValueError(f"unknown retrieval.backend={backend!r}; expected bge|bm25|hybrid")
    enc = BGE(rf["retriever_model"], rf["bge_query_prefix"], int(rf["encode_batch_size"]))
    cache_dir = ppath(cfg["paths"]["processed_dir"]) / "cache"
    emb_path = cache_dir / retrieval_cfg.get("bge_doc_cache", "bge_news_meta_emb.npy")
    if emb_path.exists() and np.load(emb_path, mmap_mode="r").shape[0] == len(ids):
        emb = np.load(emb_path)
    else:
        docs = build_news_doc_texts(nm, cfg, load_entity_labels(cfg))
        print(f"encoding metadata-enriched news docs -> {emb_path.name}")
        emb = enc.enc(docs, is_query=False)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, emb)
    news_docs = build_news_doc_texts(nm, cfg, load_entity_labels(cfg))
    doc_toks = {n: simple_tokenize(news_docs[i]) for i, n in enumerate(ids)}
    q_toks_cache = {}
    tsub = targets[targets.impression_id.isin(imps)]

    def _norm_scores(x):
        x = np.asarray(x, dtype=np.float32)
        if len(x) == 0:
            return x
        lo, hi = float(np.min(x)), float(np.max(x))
        if hi <= lo:
            return np.zeros_like(x, dtype=np.float32)
        return (x - lo) / (hi - lo)

    def rank_query(row, pool):
        """Rank one candidate pool for a query row using BGE, BM25, or hybrid."""
        prow = [id2row[p] for p in pool]
        score = np.zeros(len(pool), dtype=np.float32)
        if backend in {"bge", "hybrid"}:
            bge_score = emb[prow] @ E[row]
            weight = float(retrieval_cfg.get("bge_weight", 0.5 if backend == "hybrid" else 1.0))
            score += weight * _norm_scores(bge_score)
        if backend in {"bm25", "hybrid"}:
            qt = q_toks_cache.get(row)
            if qt is None:
                qt = simple_tokenize(flat[row])
                q_toks_cache[row] = qt
            bm25_score = bm25_scores(
                qt, [doc_toks[p] for p in pool],
                k1=float(retrieval_cfg.get("bm25_k1", 1.5)),
                b=float(retrieval_cfg.get("bm25_b", 0.75)),
            )
            weight = float(retrieval_cfg.get("bm25_weight", 0.5 if backend == "hybrid" else 1.0))
            score += weight * _norm_scores(bm25_score)
        order = np.argsort(-score)
        return [pool[j] for j in order]

    def topk(row, pool, K):
        return set(rank_query(row, pool)[:K])

    def rrf_topk(rows, pool, K, c=60):
        """Reciprocal-rank fusion of several query rankings over ONE pool -> top-K set."""
        score = np.zeros(len(pool))
        pos = {p: i for i, p in enumerate(pool)}
        for row in rows:
            ranked = rank_query(row, pool)
            for rank, nid in enumerate(ranked):
                score[pos[nid]] += 1.0 / (c + rank + 1)
        top = np.argsort(-score)[:K]
        return set(pool[j] for j in top)

    def src_targets(r, which):
        if which == "A":
            pool = [p for p in pool_of.get(r.impression_id, []) if p in id2row]
            stg = {s: [t for t in getattr(r, f"{s}_target") if t in set(pool)] for s in SOURCES}
            pool_for = {t: pool for s in SOURCES for t in stg[s]}
        else:
            fr = fut.get(r.impression_id, {})
            origin = fr.get("_origin", {})
            stg = {s: [t for t in fr.get(s, []) if t in id2row and t in origin] for s in SOURCES}
            pool_for = {}
            for s in SOURCES:
                for t in stg[s]:
                    if t not in pool_for:
                        pool_for[t] = [p for p in pool_of.get(origin[t], []) if p in id2row]
        return stg, pool_for

    # chain: B3 floor -> Base 0-shot -> SFT -> Teacher (the target-based teacher IS the ceiling,
    # since it writes queries from the answer). No separate oracle: the old B4sub (true-target
    # sub-cats via template) was a weaker construct than the target teacher and is dropped.
    methods = ["B3"] + [f"Z_{d}" for d in DIVS] + [f"S_{d}" for d in DIVS] + [f"T_{d}" for d in DIVS]
    per = {me: {s: {} for s in SOURCES} for me in methods}        # Metric 1 (per-source micro)
    agg = {me: {} for me in methods}                              # Metric 2 multi-intent union/RRF
    agg1 = {me: {} for me in methods}                             # Metric 2 single-objective (P-only)

    # Encode ALL 4 intents' queries for every moment. The policy is multi-query per (intent,div):
    # emb_at maps key -> LIST of rows (the N sampled / teacher queries), capped to N_EVAL so the
    # union is the SAME size across teacher/SFT/base (recall via union grows with #queries — so we
    # control it). B3 stays a single template query (wrapped in a 1-elem list for uniformity).
    flat, idx, items, emb_at = [], [], {}, {}

    def add(key, qlist):
        rows = []
        for q in qlist:
            if q:
                rows.append(len(flat)); flat.append(q)
        emb_at[key] = rows

    for which in ["A", "B"]:
        for r in tsub.itertuples(index=False):
            stg, pool_for = src_targets(r, which)
            items[(which, r.impression_id)] = (stg, pool_for)
            ph = csr.get(r.impression_id, {"profile_cats": [], "context_cats": [], "novel_cats": []})
            for s in SOURCES:
                for d in DIVS:
                    add((f"T_{d}", which, r.impression_id, s),
                        (teach.get(r.impression_id, {}).get(s, {}).get(d, []) or [])[:N_EVAL])
                    add((f"Z_{d}", which, r.impression_id, s),
                        (base.get(r.impression_id, {}).get(s, {}).get(d, []) or [])[:N_EVAL])
                    add((f"S_{d}", which, r.impression_id, s),
                        (sft.get(r.impression_id, {}).get(s, {}).get(d, []) or [])[:N_EVAL])
                add(("B3", which, r.impression_id, s),
                    [b3_query_fair(s, ph["profile_cats"], ph["context_cats"], ph["novel_cats"])])

    print(f"encoding {len(flat):,} queries...")
    E = enc.enc(flat, is_query=True)

    def hit_union(rows, t, pool, K):
        """True if target t is in the top-K of ANY of the queries (rows) — union recall."""
        return any(t in topk(row, pool, K) for row in rows)

    # ---- Metric 1: per-source micro — union over that (intent,div)'s N queries ----
    for (me, which, imp, s), rows in emb_at.items():
        stg, pool_for = items[(which, imp)]
        tg = stg[s]
        if not tg or not rows:
            continue
        for K in ks:
            hits = sum(1 for t in tg if hit_union(rows, t, pool_for[t], K))
            per[me][s].setdefault((which, K), []).append(hits / len(tg))

    # ---- Metric 2: aggregate (system coverage of the WHOLE next-K set T(m)) ----
    # MULTI = ALL intents' ALL queries combined (A: RRF over the query set; B: union-over-queries).
    # SINGLE = personalized's queries alone covering full T(m) (the H1 multi-vs-single contrast).
    for which in ["A", "B"]:
        for r in tsub.itertuples(index=False):
            imp = r.impression_id
            stg, pool_for = items[(which, imp)]
            Tm = [t for s in SOURCES for t in stg[s]]            # full next-K set (allow dup across srcs)
            Tm = list(dict.fromkeys(Tm))                          # dedup, keep order
            if not Tm:
                continue
            for me in methods:
                # me already encodes the div (e.g. "Z_high"); collect the 4 intents' query rows
                # at that method/div (each is a LIST of N) -> MULTI. personalized's rows -> SINGLE.
                allrows = [row for s in SOURCES for row in emb_at.get((me, which, imp, s), [])]
                prows = [row for row in emb_at.get((me, which, imp, "personalized"), [])]
                if not allrows:
                    continue
                for K in ks:
                    if which == "A":
                        pool = pool_for[Tm[0]]                     # single shared pool in protocol A
                        hit = len(rrf_topk(allrows, pool, K) & set(Tm))
                        agg[me].setdefault((which, K), []).append(hit / len(Tm))
                        if prows:
                            h1 = len(rrf_topk(prows, pool, K) & set(Tm))
                            agg1[me].setdefault((which, K), []).append(h1 / len(Tm))
                    else:
                        hit = sum(1 for t in Tm
                                  if any(t in topk(row, pool_for[t], K) for row in allrows))
                        agg[me].setdefault((which, K), []).append(hit / len(Tm))
                        if prows:
                            h1 = sum(1 for t in Tm
                                     if any(t in topk(row, pool_for[t], K) for row in prows))
                            agg1[me].setdefault((which, K), []).append(h1 / len(Tm))

    # ---- table ----
    def m(vals):
        return f"{np.mean(vals):.3f}" if vals else "  - "

    out = []
    out.append("# SFT model vs teacher / floor / ceiling — held-out test users, per-source micro recall")
    out.append(f"\n*{len(imps):,} test moments ({test.user_id.nunique()} held-out users) · "
               f"frozen {backend} retriever over metadata-enriched news docs · "
               f"{args.n_eval} queries/(intent,div) union (same N all methods) · "
               f"same moment set for all methods.*\n")
    out.append("Chain: **B3 floor → Base 0-shot → SFT → Teacher (ceiling)**. "
               "B3 = fair template floor. **Z_d** = UNTRAINED base zero-shot (same prompt/div as SFT — "
               "isolates 'did our DATA help' from base ability). **S_d** = our SFT model. "
               "**T_d** = target-based teacher (writes queries FROM the answer) = the CEILING SFT distils "
               "toward. NOTE: the teacher is a true ceiling only under Protocol B (it saw next-5); under "
               "Protocol A it wrote for next-5, not the current screen, so it can sit below Base there.\n")
    method_order = (["B3"] + [f"Z_{d}" for d in DIVS]
                    + [m for d in DIVS for m in (f"S_{d}", f"T_{d}")])
    label = {"B3": "B3 template (floor)",
             **{f"Z_{d}": f"Base 0-shot div={d}" for d in DIVS},
             **{f"S_{d}": f"**SFT div={d}**" for d in DIVS},
             **{f"T_{d}": f"Teacher div={d} (ceiling)" for d in DIVS}}
    out.append("\n# Metric 1 — per-source micro Recall@K (each intent works; E/Z don't collapse)\n")
    for which, wname in [("A", "Protocol A — RERANK (current impression clicks / ~24 pool)"),
                         ("B", "Protocol B — RETRIEVAL micro (next-5 clicks / own source pool)")]:
        out.append(f"\n## {wname}\n")
        cols = [f"{s[:4].upper()}@{k}" for s in SOURCES for k in ks]
        out.append("| method | " + " | ".join(cols) + " |")
        out.append("|" + "---|" * (len(cols) + 1))
        for me in method_order:
            cells = [m(per[me][s].get((which, k), [])) for s in SOURCES for k in ks]
            out.append(f"| {label[me]} | " + " | ".join(cells) + " |")

    # ---- Metric 2 table: aggregate coverage, multi-intent vs single-objective ----
    out.append("\n\n# Metric 2 — aggregate Recall@K: total coverage of next-K, MULTI-intent vs SINGLE\n")
    out.append("*Denominator = the whole moment's target set T(m). MULTI = all 4 intents' queries "
               "combined (Protocol A: RRF-fused top-K; Protocol B: union-over-queries, micro). "
               "SINGLE = the personalized query alone covering all of T(m) — the H1 contrast: "
               "one well-written objective cannot cover coexisting intents.*\n")
    for which, wname in [("A", "Protocol A — single screen, RRF top-K"),
                         ("B", "Protocol B — next-5 cross-screen, union-over-queries (micro)")]:
        out.append(f"\n## {wname}\n")
        cols = [f"@{k}" for k in ks]
        out.append("| method | coverage | " + " | ".join(cols) + " |")
        out.append("|" + "---|" * (len(ks) + 2))
        for me in method_order:
            multi = [m(agg[me].get((which, k), [])) for k in ks]
            out.append(f"| {label[me]} | MULTI (4 intents) | " + " | ".join(multi) + " |")
            single = [m(agg1[me].get((which, k), [])) for k in ks]
            out.append(f"| {label[me]} | single (P-only) | " + " | ".join(single) + " |")

    table = "\n".join(out) + "\n"
    Path(ppath("reports/eval_sft_table.md")).write_text(table)
    print(table)
    print("written -> reports/eval_sft_table.md")


if __name__ == "__main__":
    main()
