"""Evaluate the LLM-generated queries (3 div levels) against the baselines, same metrics.

For the moments that have LLM queries (llm_queries_<source>.jsonl), score each div level
(0.8/0.5/0.2) with the frozen retriever under BOTH protocols and report per-source
(Metric 1, micro) + aggregate (Metric 2). Alongside, on the SAME moment set, recompute the
reference baselines B3 (template) and B4-sub (ceiling) so the comparison is apples-to-apples.

  Protocol A : target = current impression clicks, pool = current ~24 candidates.
  Protocol B : target = next-5 clicks, each judged in its OWN source-impression pool (micro).

Run: python src/eval_llm_queries.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    DIVS,
    SOURCES,
    TEMPLATES,
    build_future_targets,
    build_news_doc_texts,
    canon_div,
    cat_phrase,
    category_counter,
    context_categories,
    join_phrases,
    load_config,
    load_entity_labels,
    load_news_lookups,
    ppath,
    top_categories,
)


def subcat_phrase(s):
    return s.replace("_", " ").replace("-", " ") if s else ""


def b3_query_fair(source, profile_cats, context_cats, novel_cats):
    """FAIR B3 template: category comes from the INPUT side (profile / context), never target.
    Each intent reads the field it should (P<-profile, E<-novel beyond profile, T/Z<-context)."""
    if source == "personalized":
        c = join_phrases([cat_phrase(x) for x in (profile_cats[:2] or ["general"])])
        return f"personalized long term interest {c} news updates analysis"
    if source == "exploratory":
        c = join_phrases([cat_phrase(x) for x in (novel_cats[:2] or ["new"])])
        return f"exploratory novel category outside usual interests {c} news"
    if source == "trending":
        c = join_phrases([cat_phrase(x) for x in (context_cats[:2] or ["general"])])
        return f"trending popular high click volume {c} news today"
    # zeitgeist
    c = join_phrases([cat_phrase(x) for x in (context_cats[:2] or ["news"])])
    return f"zeitgeist breaking current event burst {c} developments today"


def b4_sub_query(source, tg_ids, cat_of, sub_of, top_n=2):
    subs = [s for s, _ in category_counter(tg_ids, sub_of).most_common(top_n) if s]
    ph = [subcat_phrase(s) for s in subs] or \
         [cat_phrase(c) for c, _ in category_counter(tg_ids, cat_of).most_common(top_n)]
    return TEMPLATES[source][0].format(topic=join_phrases(ph))


class BGE:
    def __init__(self, name, prefix, bs=64):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.t = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.m = AutoModel.from_pretrained(name).to(self.dev).eval()
        self.prefix, self.bs = prefix, bs

    def enc(self, texts, is_query=True):
        texts = [(self.prefix + (t or "")) if is_query else (t or "") for t in texts]
        out = []
        with self.t.no_grad():
            for i in range(0, len(texts), self.bs):
                e = self.tok(texts[i:i + self.bs], padding=True, truncation=True,
                             max_length=256, return_tensors="pt").to(self.dev)
                out.append(self.m(**e).last_hidden_state[:, 0].cpu().numpy().astype(np.float32))
        x = np.concatenate(out) if out else np.zeros((0, 768), np.float32)
        return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="1,3,5,10", help="comma-sep recall cutoffs")
    args = ap.parse_args()
    cfg = load_config()
    rf = cfg["recall_filter"]
    ks = [int(x) for x in args.ks.split(",")]
    future_k = int(cfg["target"]["future_k"])

    # ---- load LLM queries (by-source) keyed by (impression_id, source) ----
    pref = cfg["llm_query"]["by_source_prefix"]
    llmq = {}  # impression_id -> {source -> {div -> query}}
    for s in SOURCES:
        p = ppath(f"{pref}{s}.jsonl")
        if not p.exists():
            print(f"missing {p}")
            return
        for line in open(p):
            o = json.loads(line)
            # normalize div keys (legacy numeric -> word) so old + new exports both load
            llmq.setdefault(o["impression_id"], {})[s] = {canon_div(k): o[k]
                                                          for k in o if canon_div(k) in DIVS}
    imps = set(llmq)
    print(f"LLM-query moments: {len(imps):,}")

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

    # Per-impression input-side categories for the FAIR B3 (profile / context / novel-beyond-profile).
    csamp = pd.read_parquet(ppath(cfg["paths"]["sft_conflict_samples_parquet"]))
    csamp = csamp[csamp.impression_id.isin(imps)].drop_duplicates("impression_id")
    csr = {}
    for r in csamp.itertuples(index=False):
        prof_cats = top_categories(list(r.profile_history), cat_of, 3)
        ctx_cats = context_categories(getattr(r, "context_text", "") or "", 3)
        prof_top5 = set(top_categories(list(r.profile_history), cat_of, 5))
        novel = [c for c in top_categories(list(r.target_exploratory), cat_of, 3) if c not in prof_top5]
        csr[r.impression_id] = {"profile_cats": prof_cats, "context_cats": ctx_cats,
                                "novel_cats": novel}

    enc = BGE(rf["retriever_model"], rf["bge_query_prefix"], int(rf["encode_batch_size"]))
    cache_dir = ppath(cfg["paths"]["processed_dir"]) / "cache"
    emb_path = cache_dir / cfg.get("retrieval", {}).get("bge_doc_cache", "bge_news_meta_emb.npy")
    if emb_path.exists() and np.load(emb_path, mmap_mode="r").shape[0] == len(ids):
        emb = np.load(emb_path)
    else:
        docs = build_news_doc_texts(nm, cfg, load_entity_labels(cfg))
        emb = enc.enc(docs, is_query=False)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, emb)

    # only the target rows for our moments
    tsub = targets[targets.impression_id.isin(imps)]

    def topk(qe, pool, K):
        prow = [id2row[p] for p in pool]
        order = np.argsort(-(emb[prow] @ qe))[:K]
        return set(pool[j] for j in order)

    # accumulators: method -> source -> K -> list ; plus aggregate
    methods = [f"LLM_{d}" for d in DIVS] + ["B3", "B4sub"]
    per = {m: {s: {} for s in SOURCES} for m in methods}  # source -> (which,K) -> list

    # Build all query strings to encode in one batch: (method, which, imp, source) -> text
    flat, idx = [], []
    items = {}  # (which, imp) -> (src_tg, pool_for)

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

    for which in ["A", "B"]:
        for r in tsub.itertuples(index=False):
            stg, pool_for = src_targets(r, which)
            items[(which, r.impression_id)] = (stg, pool_for)
            # FAIR B3 inputs (input-side only, never target):
            ph = csr.get(r.impression_id, {})
            profile_cats = ph["profile_cats"]
            context_cats = ph["context_cats"]
            novel_cats = ph["novel_cats"]
            for s in SOURCES:
                if not stg[s]:
                    continue
                # LLM queries (3 divs)
                for d in DIVS:
                    q = llmq[r.impression_id][s][d]
                    flat.append(q); idx.append((f"LLM_{d}", which, r.impression_id, s))
                # B3 fair template (profile/context, no target)
                flat.append(b3_query_fair(s, profile_cats, context_cats, novel_cats))
                idx.append(("B3", which, r.impression_id, s))
                # B4 ceiling sub
                flat.append(b4_sub_query(s, stg[s], cat_of, sub_of)); idx.append(("B4sub", which, r.impression_id, s))

    print(f"encoding {len(flat):,} queries...")
    E = enc.enc(flat, is_query=True)

    # score per-source micro
    for k_i, (m, which, imp, s) in enumerate(idx):
        stg, pool_for = items[(which, imp)]
        tg = stg[s]
        qe = E[k_i]
        for K in ks:
            hits = sum(1 for t in tg if t in topk(qe, pool_for[t], K))
            # store under protocol-tagged key
            per[m][s].setdefault((which, K), [])
            per[m][s][(which, K)].append(hits / len(tg))

    # ---- ONE BIG markdown table ----
    def m(vals):
        return f"{np.mean(vals):.3f}" if vals else "  - "

    out = []
    out.append("# LLM-generated queries vs baselines — per-source micro recall")
    out.append(f"\n*{len(imps):,} moments · frozen metadata-enriched BGE doc index · same moment set for all methods.*")
    out.append("\nB3 = fair template (profile/context categories, never target). "
               "LLM_{div} = our Sonnet-4.6 queries at 3 diversity levels. B4sub = oracle ceiling "
               "(query reverse-built from TRUE target sub-categories).\n")
    method_order = ["B3"] + [f"LLM_{d}" for d in DIVS] + ["B4sub"]
    _divname = {"high": "high (broad)", "medium": "medium", "low": "**low (focused)**"}
    label = {"B3": "B3 template (floor)", "B4sub": "B4 ceiling (oracle)",
             **{f"LLM_{d}": f"LLM div={_divname.get(d, d)}" for d in DIVS}}
    for which, wname in [("A", "Protocol A — RERANK (current impression clicks / ~24 pool)"),
                         ("B", "Protocol B — RETRIEVAL micro (next-5 clicks / own source pool)")]:
        out.append(f"\n## {wname}\n")
        # header
        cols = []
        for s in SOURCES:
            for k in ks:
                cols.append(f"{s[:4].upper()}@{k}")
        out.append("| method | " + " | ".join(cols) + " |")
        out.append("|" + "---|" * (len(cols) + 1))
        for me in method_order:
            cells = []
            for s in SOURCES:
                for k in ks:
                    cells.append(m(per[me][s].get((which, k), [])))
            out.append(f"| {label[me]} | " + " | ".join(cells) + " |")
    table = "\n".join(out) + "\n"
    Path(ppath("reports/eval_llm_table.md")).write_text(table)
    print(table)
    print(f"\nwritten -> reports/eval_llm_table.md")


if __name__ == "__main__":
    main()
