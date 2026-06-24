"""Evaluate the SFT-trained model against teacher / floor / ceiling on HELD-OUT test users.

The SFT model (verl LoRA, merged to HF) generates ONE query per test row
(moment x intent x div) with vLLM (greedy). We then score those queries through the
EXACT same frozen-BGE recall protocol as src/eval_llm_queries.py, on the SAME 238 test
moments, against:
  - B3        : fair template (profile/context categories, never target) -- the floor.
  - Teacher_d : the Bedrock Sonnet-4.6 query that SFT learned to imitate (same moment).
  - SFT_d     : OUR trained model's query (the thing under test).
  - B4sub     : oracle ceiling (query reverse-built from TRUE target sub-categories).
for d in {0.8, 0.5, 0.2}, per source, both protocols, @ k in {1,3,5,10}.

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
    build_future_targets,
    category_counter,
    context_categories,
    load_config,
    load_news_lookups,
    ppath,
    top_categories,
)
from eval_llm_queries import BGE, DIVS, b3_query_fair, b4_sub_query  # noqa: E402


def gen_sft_queries(model_path, test_df, out_path, max_len, regen):
    """Generate one query per test row with the SFT model (vLLM, greedy). Cache to jsonl."""
    if out_path.exists() and not regen:
        gen = {}
        for line in open(out_path):
            o = json.loads(line)
            gen[o["impression_id"]] = o["queries"]
        # only reuse if it covers every test moment
        if set(test_df.impression_id.unique()).issubset(set(gen)):
            print(f"reusing cached SFT queries: {out_path} ({len(gen):,} moments)")
            return gen
        print("cache incomplete -> regenerating")

    # HF generate (vLLM 0.11 is ABI-incompatible with transformers 5.12 in verl2:
    # it calls tokenizer.all_special_tokens_extended which 5.12 removed). HF batched
    # greedy is plenty fast for 2,856 short gens on one A100.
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

    print(f"HF generating {len(prompts):,} queries with {model_path} ...")
    texts, BS = [], 64
    for i in range(0, len(prompts), BS):
        batch = prompts[i:i + BS]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
        for j in range(len(batch)):
            g = out[j][enc["input_ids"].shape[1]:]
            texts.append(tok.decode(g, skip_special_tokens=True))
        print(f"  {min(i + BS, len(prompts))}/{len(prompts)}", end="\r")
    print()

    gen = {}
    for (imp, s, d), t in zip(keys, texts):
        q = t.strip().splitlines()[0].strip() if t.strip() else ""
        gen.setdefault(imp, {}).setdefault(s, {})[d] = q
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
    # ---- SFT model queries (generate or reuse cache) ----
    sft = gen_sft_queries(ppath(args.model), test,
                          ppath("data/processed/cache/sft_queries_test.jsonl"),
                          max_len, args.regen)
    # ---- BASE zero-shot control: UNTRAINED model, SAME prompt/div. Isolates "did OUR DATA help"
    #      from "is the base model already good / is it just prompt engineering". ----
    base = gen_sft_queries(args.base_model, test,
                           ppath("data/processed/cache/base_zeroshot_queries_test.jsonl"),
                           max_len, args.regen)

    # ---- teacher (Bedrock) queries for the SAME moments ----
    pref = cfg["llm_query"]["by_source_prefix"]
    teach = {}  # imp -> {source -> {div -> q}}
    for s in SOURCES:
        for line in open(ppath(f"{pref}{s}.jsonl")):
            o = json.loads(line)
            if o["impression_id"] in imps:
                teach.setdefault(o["impression_id"], {})[s] = {d: o[d] for d in DIVS}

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

    enc = BGE(rf["retriever_model"], rf["bge_query_prefix"], int(rf["encode_batch_size"]))
    emb = np.load(ppath(cfg["paths"]["processed_dir"]) / "cache" / "bge_news_emb.npy")
    tsub = targets[targets.impression_id.isin(imps)]

    def topk(qe, pool, K):
        prow = [id2row[p] for p in pool]
        order = np.argsort(-(emb[prow] @ qe))[:K]
        return set(pool[j] for j in order)

    def rrf_topk(qembs, pool, K, c=60):
        """Reciprocal-rank fusion of several query rankings over ONE pool -> top-K set."""
        prow = [id2row[p] for p in pool]
        M = emb[prow]
        score = np.zeros(len(pool))
        for qe in qembs:
            order = np.argsort(-(M @ qe))            # best first
            ranks = np.empty(len(pool), dtype=np.int64)
            ranks[order] = np.arange(len(pool))      # 0 = best
            score += 1.0 / (c + ranks + 1)           # rank starts at 1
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

    methods = ["B3"] + [f"Z_{d}" for d in DIVS] + [f"T_{d}" for d in DIVS] + [f"S_{d}" for d in DIVS] + ["B4sub"]
    per = {me: {s: {} for s in SOURCES} for me in methods}        # Metric 1 (per-source micro)
    agg = {me: {} for me in methods}                              # Metric 2 multi-intent union/RRF
    agg1 = {me: {} for me in methods}                             # Metric 2 single-objective (P-only)

    # Encode ALL 4 intents' queries for every moment (so aggregate has the full Q(m), even when a
    # source has no target of its own — its query may still cover another source's target).
    # B4sub only exists where the source HAS a target (oracle needs it). emb_at maps key -> row.
    flat, idx, items, emb_at = [], [], {}, {}
    for which in ["A", "B"]:
        for r in tsub.itertuples(index=False):
            stg, pool_for = src_targets(r, which)
            items[(which, r.impression_id)] = (stg, pool_for)
            ph = csr.get(r.impression_id, {"profile_cats": [], "context_cats": [], "novel_cats": []})
            for s in SOURCES:
                for d in DIVS:
                    tq = teach.get(r.impression_id, {}).get(s, {}).get(d, "")
                    flat.append(tq); idx.append((f"T_{d}", which, r.impression_id, s))
                    zq = base.get(r.impression_id, {}).get(s, {}).get(d, "")
                    flat.append(zq); idx.append((f"Z_{d}", which, r.impression_id, s))
                    sq = sft.get(r.impression_id, {}).get(s, {}).get(d, "")
                    flat.append(sq); idx.append((f"S_{d}", which, r.impression_id, s))
                flat.append(b3_query_fair(s, ph["profile_cats"], ph["context_cats"], ph["novel_cats"]))
                idx.append(("B3", which, r.impression_id, s))
                if stg[s]:
                    flat.append(b4_sub_query(s, stg[s], cat_of, sub_of))
                    idx.append(("B4sub", which, r.impression_id, s))

    print(f"encoding {len(flat):,} queries...")
    E = enc.enc(flat)
    for row, key in enumerate(idx):
        emb_at[key] = row

    # ---- Metric 1: per-source micro (only sources with a target of their own) ----
    for (me, which, imp, s), row in emb_at.items():
        stg, pool_for = items[(which, imp)]
        tg = stg[s]
        if not tg:
            continue
        qe = E[row]
        for K in ks:
            hits = sum(1 for t in tg if t in topk(qe, pool_for[t], K))
            per[me][s].setdefault((which, K), []).append(hits / len(tg))

    # ---- Metric 2: aggregate (system coverage of the WHOLE next-K set T(m)) ----
    # multi = all intents' queries combined (A: RRF top-K; B: union-over-queries, micro).
    # single = personalized query ALONE covering the full T(m) (the H1 multi-vs-single contrast).
    for which in ["A", "B"]:
        for r in tsub.itertuples(index=False):
            imp = r.impression_id
            stg, pool_for = items[(which, imp)]
            Tm = [t for s in SOURCES for t in stg[s]]            # full next-K set (allow dup across srcs)
            Tm = list(dict.fromkeys(Tm))                          # dedup, keep order
            if not Tm:
                continue
            for me in methods:
                qembs = [E[emb_at[(me, which, imp, s)]] for s in SOURCES
                         if (me, which, imp, s) in emb_at]
                if not qembs:
                    continue
                p_key = (me, which, imp, "personalized")
                p_emb = E[emb_at[p_key]] if p_key in emb_at else None
                for K in ks:
                    if which == "A":
                        pool = pool_for[Tm[0]]                     # single shared pool in protocol A
                        hit = len(rrf_topk(qembs, pool, K) & set(Tm))
                        agg[me].setdefault((which, K), []).append(hit / len(Tm))
                        if p_emb is not None:
                            h1 = len(topk(p_emb, pool, K) & set(Tm))
                            agg1[me].setdefault((which, K), []).append(h1 / len(Tm))
                    else:
                        hit = sum(1 for t in Tm
                                  if any(t in topk(qe, pool_for[t], K) for qe in qembs))
                        agg[me].setdefault((which, K), []).append(hit / len(Tm))
                        if p_emb is not None:
                            h1 = sum(1 for t in Tm if t in topk(p_emb, pool_for[t], K))
                            agg1[me].setdefault((which, K), []).append(h1 / len(Tm))

    # ---- table ----
    def m(vals):
        return f"{np.mean(vals):.3f}" if vals else "  - "

    out = []
    out.append("# SFT model vs teacher / floor / ceiling — held-out test users, per-source micro recall")
    out.append(f"\n*{len(imps):,} test moments ({test.user_id.nunique()} held-out users) · "
               f"frozen BGE-base-en-v1.5 · greedy decode · same moment set for all methods.*\n")
    out.append("B3 = fair template floor. **Z_d** = UNTRAINED base model zero-shot (same prompt/div "
               "as SFT — isolates 'did our DATA help' from base ability / prompt engineering). "
               "**T_d** = Bedrock teacher (what SFT imitated). **S_d** = our SFT model. "
               "B4sub = oracle ceiling (TRUE target sub-cats).\n")
    method_order = ["B3", "Z_0.8", "Z_0.5", "Z_0.2", "T_0.8", "S_0.8", "T_0.5", "S_0.5", "T_0.2", "S_0.2", "B4sub"]
    label = {"B3": "B3 template (floor)",
             "Z_0.8": "Base 0-shot div0.8", "Z_0.5": "Base 0-shot div0.5", "Z_0.2": "Base 0-shot div0.2",
             "T_0.8": "Teacher div0.8", "S_0.8": "**SFT div0.8**",
             "T_0.5": "Teacher div0.5", "S_0.5": "**SFT div0.5**",
             "T_0.2": "Teacher div0.2", "S_0.2": "**SFT div0.2**",
             "B4sub": "B4 ceiling (oracle)"}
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
