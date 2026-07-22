"""Decouple test: does BM25 help once we stop feeding it the verbose profile-voice
query and instead feed it only the extracted entities / proper nouns / quoted spans?

Regenerates greedy queries once, saves them, then compares offline:
  - dense only
  - dense + BM25(full query)      [the earlier, possibly-crippled variant]
  - dense + BM25(keywords only)   [entities/proper-nouns/quoted spans]
  - BM25(keywords) only
across a per-intent alpha sweep.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import (
    EmbeddingClient, NewsEmbeddingCache, query_input, default_news_meta,
    clean_text, truncate_words, MAX_ABSTRACT_CHARS,
)
from sft_common import load_config, load_entity_labels

INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]
_TOK = re.compile(r"[a-z0-9]+")
_STOP = set(
    "the a an of to in on for and or with at by from as is are be this that "
    "user may interested coverage given their recent prior particularly focus "
    "focusing about story stories news content likely such they them there here "
    "have has been will would could should can also more most other others while "
    "who whom which what when where why how into over under between across during "
    "including especially specifically particularly around toll their his her its".split()
)


def toks(text: str) -> list[str]:
    return [t for t in _TOK.findall(text.lower()) if t not in _STOP and len(t) > 1]


# --- keyword extraction from a verbose query ---
# Keep: quoted spans, and capitalized-word sequences (proper nouns), dropping the
# leading capital of a sentence when it is a stopword like "This"/"The"/"Additionally".
_QUOTED = re.compile(r"[\"']([^\"']{2,})[\"']")
_PROPER = re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)\b")
_SENT_LEAD = set("This The A An Additionally Given Their They Focus Focusing Prioritize "
                 "Emphasize Include Coverage User".split())


def extract_keywords(query: str) -> str:
    if not query:
        return ""
    parts: list[str] = []
    for m in _QUOTED.findall(query):
        parts.append(m)
    for m in _PROPER.findall(query):
        words = m.split()
        # strip a leading sentence-start stopword if the span has more words
        if len(words) > 1 and words[0] in _SENT_LEAD:
            words = words[1:]
        elif len(words) == 1 and words[0] in _SENT_LEAD:
            continue
        if words:
            parts.append(" ".join(words))
    return " ".join(parts)


def parse_query(text: str, max_tokens: int = 220) -> str:
    raw = text or ""
    start = raw.find("<answer>")
    if start < 0:
        return ""
    start += len("<answer>")
    end = raw.find("</answer>", start)
    body = raw[start:] if end < 0 else raw[start:end]
    try:
        obj = json.loads(body.strip())
    except Exception:  # noqa: BLE001
        return ""
    if not isinstance(obj, dict):
        return ""
    v = obj.get("query")
    if not isinstance(v, str) or not v.strip():
        return ""
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(words[:max_tokens]) if len(words) > max_tokens else v.strip()


def ndcg(ranked, targets, k=10):
    if not targets:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in targets)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(targets), k) + 1))
    return dcg / idcg if idcg else 0.0


class BM25Doc:
    def __init__(self, meta, labels):
        self.meta = meta
        self.labels = labels
        self._c = {}

    def dt(self, nid):
        nid = str(nid)
        if nid in self._c:
            return self._c[nid]
        if nid not in self.meta.index:
            self._c[nid] = []
            return []
        m = self.meta.loc[nid]
        ents = m.get("entity_ids", [])
        if hasattr(ents, "tolist"):
            ents = ents.tolist()
        ent_s = " ".join(self.labels.get(str(e), str(e)) for e in (ents or []))
        text = " ".join([clean_text(m.get("category", "")), clean_text(m.get("subcategory", "")),
                         clean_text(m.get("title", "")),
                         truncate_words(clean_text(m.get("abstract", "")), MAX_ABSTRACT_CHARS), ent_s])
        t = toks(text)
        self._c[nid] = t
        return t

    def scores(self, query, cand_ids, k1=1.5, b=0.75):
        docs = [self.dt(c) for c in cand_ids]
        n = len(docs)
        avgdl = sum(len(d) for d in docs) / max(1, n)
        df = Counter()
        for d in docs:
            for w in set(d):
                df[w] += 1
        q = toks(query)
        out = np.zeros(n)
        for i, d in enumerate(docs):
            tf = Counter(d)
            dl = len(d)
            s = 0.0
            for w in q:
                if w not in tf:
                    continue
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * dl / max(1, avgdl)))
            out[i] = s
        return out


def znorm(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / x.std() if x.std() > 1e-9 else np.zeros_like(x)


def sample_balanced(paths, per_intent, seed=42):
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)

    def io(rm):
        gt = rm["ground_truth"] if isinstance(rm, dict) else rm
        g = json.loads(gt) if isinstance(gt, str) else gt
        return g["intent"]

    df["_intent"] = df["reward_model"].map(io)
    rng = np.random.default_rng(seed)
    picks = []
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        n = min(per_intent, len(sub))
        picks.append(df.loc[rng.choice(sub.index.to_numpy(), size=n, replace=False)])
    return pd.concat(picks, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val-glob", default="data/processed/mind_candidate_aware_intent_next1/val-*.parquet")
    ap.add_argument("--per-intent", type=int, default=256)
    ap.add_argument("--out", default="reports/mind_candidate_aware_bm25_keyword.md")
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--queries-cache", default="reports/_bm25_decouple_queries.json")
    args = ap.parse_args()

    val_paths = sorted(str(p) for p in Path().glob(args.val_glob))
    sample = sample_balanced(val_paths, args.per_intent)
    print(f"sampled {len(sample)} rows")

    # regenerate greedy queries (or load cache)
    cache_path = Path(args.queries_cache)
    if cache_path.exists():
        queries = json.loads(cache_path.read_text())
        print(f"loaded {len(queries)} cached queries")
    else:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(args.checkpoint)
        prompts = []
        for _, r in sample.iterrows():
            msgs = [dict(m) for m in r["prompt"]]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
                  max_model_len=9600, enforce_eager=True, tensor_parallel_size=1)
        gen = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
        queries = [parse_query(g.outputs[0].text) for g in gen]
        del llm
        cache_path.write_text(json.dumps(queries))
        print(f"generated + cached {len(queries)} queries")

    keywords = [extract_keywords(q) for q in queries]

    cfg = load_config()
    labels = load_entity_labels(cfg)
    meta = default_news_meta().set_index("news_id")
    bm25 = BM25Doc(meta, labels)
    cache = NewsEmbeddingCache()
    client = EmbeddingClient()

    valid = [(i, q) for i, q in enumerate(queries) if q]
    qemb = {}
    B = 64
    for s in range(0, len(valid), B):
        ch = valid[s:s + B]
        embs = client.embed([query_input(q) for _, q in ch])
        for (i, _), e in zip(ch, embs):
            qemb[i] = e.astype(np.float32)

    alphas = [0.0, 0.3, 0.5, 0.8, 1.2, 2.0]
    # variants: dense, dense+bm25full(a), dense+bm25kw(a), bm25kw-only
    res = {v: {it: defaultdict(list) for it in INTENTS} for v in ["dense", "full", "kw"]}
    kw_hit = defaultdict(list)  # how many keyword tokens survived

    for i, (_, r) in enumerate(sample.iterrows()):
        it = r["_intent"]
        gt = r["reward_model"]["ground_truth"]
        g = json.loads(gt) if isinstance(gt, str) else gt
        cand = [str(x) for x in g["candidate_items"]]
        targets = set(str(x) for x in g["target_items"])
        ids, emb = cache.get(cand)
        t = targets & set(ids)
        if not ids or not t:
            continue
        if not queries[i] or i not in qemb:
            for v in res:
                for a in alphas:
                    res[v][it][a].append(0.0)
            continue
        dense = znorm(emb @ qemb[i])
        bm_full = znorm(bm25.scores(queries[i], ids))
        bm_kw = znorm(bm25.scores(keywords[i], ids))
        kw_hit[it].append(len(toks(keywords[i])))
        for a in alphas:
            for v, bmv in [("full", bm_full), ("kw", bm_kw)]:
                fused = dense + a * bmv
                ranked = [ids[j] for j in np.argsort(-fused, kind="mergesort")]
                res[v][it][a].append(ndcg(ranked, t))
            # dense baseline stored once (a-independent) but keep per-a for uniform code
            ranked_d = [ids[j] for j in np.argsort(-dense, kind="mergesort")]
            res["dense"][it][a].append(ndcg(ranked_d, t))

    def macro(variant, a):
        return np.mean([np.mean(res[variant][it][a]) for it in INTENTS])

    lines = []
    def w(s=""):
        lines.append(s)

    w("# BM25 decouple test — full query vs extracted keywords")
    w()
    w(f"- Checkpoint: `{args.checkpoint}`  ·  {len(sample)} rows ({args.per_intent}/intent), greedy, dense z + alpha*bm25 z")
    w(f"- Mean surviving keyword tokens per query: " +
      ", ".join(f"{it}={np.mean(kw_hit[it]):.1f}" for it in INTENTS if kw_hit[it]))
    w()
    w("## Macro NDCG@10 by fusion weight")
    w()
    w("| variant | " + " | ".join(f"a={a}" for a in alphas) + " |")
    w("|" + "---|" * (len(alphas) + 1))
    w("| dense-only | " + " | ".join(f"{macro('dense', alphas[0]):.4f}" for _ in alphas) + " |")
    w("| dense+BM25(full) | " + " | ".join(f"{macro('full', a):.4f}" for a in alphas) + " |")
    w("| dense+BM25(keywords) | " + " | ".join(f"{macro('kw', a):.4f}" for a in alphas) + " |")
    w()
    w("## Per-intent, dense+BM25(keywords)")
    w()
    w("| intent | dense | " + " | ".join(f"a={a}" for a in alphas if a > 0) + " | best |")
    w("|" + "---|" * (len([a for a in alphas if a > 0]) + 3))
    for it in INTENTS:
        d = np.mean(res["dense"][it][alphas[0]])
        vals = {a: np.mean(res["kw"][it][a]) for a in alphas}
        best_a = max(vals, key=vals.get)
        cells = " | ".join(f"{vals[a]:.4f}" for a in alphas if a > 0)
        w(f"| {it} | {d:.4f} | {cells} | a={best_a}:{vals[best_a]:.4f} |")
    w()
    best_kw_macro = np.mean([max(np.mean(res["kw"][it][a]) for a in alphas) for it in INTENTS])
    w(f"- Dense-only macro: **{macro('dense', alphas[0]):.4f}**")
    w(f"- Best per-intent dense+BM25(keywords) macro: **{best_kw_macro:.4f}** (gain {best_kw_macro-macro('dense',alphas[0]):+.4f})")
    w()
    # examples of extraction
    w("## Keyword extraction examples")
    w()
    shown = 0
    for i in range(len(queries)):
        if queries[i] and keywords[i] and shown < 6:
            w(f"**full:** {queries[i][:180]}")
            w(f"**keywords:** {keywords[i]}")
            w()
            shown += 1

    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines[:40]))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
