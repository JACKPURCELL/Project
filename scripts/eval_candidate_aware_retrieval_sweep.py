"""Step 1: greedy-generate queries for a checkpoint on a balanced natural-distribution
val sample, then sweep dense / BM25 / per-intent hybrid retrieval offline.

Outputs a markdown + json report. Does not train. Uses one vLLM process for policy
generation and the existing embedding HTTP service for dense scoring.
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
    EmbeddingClient,
    NewsEmbeddingCache,
    query_input,
    default_news_meta,
    clean_text,
    truncate_words,
    MAX_ABSTRACT_CHARS,
)
from sft_common import load_config, load_entity_labels

INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]
_TOK = re.compile(r"[a-z0-9]+")
_STOP = set(
    "the a an of to in on for and or with at by from as is are be this that "
    "user may interested coverage given their recent prior particularly focus "
    "focusing about story stories news content user's likely".split()
)


def toks(text: str) -> list[str]:
    return [t for t in _TOK.findall(text.lower()) if t not in _STOP and len(t) > 1]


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
    value = obj.get("query")
    if not isinstance(value, str) or not value.strip():
        return ""
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", value)
    if len(words) > max_tokens:
        return " ".join(words[:max_tokens])
    return value.strip()


def ndcg(ranked: list[str], targets: set[str], k: int = 10) -> float:
    if not targets:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in targets)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(targets), k) + 1))
    return dcg / idcg if idcg else 0.0


def recall(ranked: list[str], targets: set[str], k: int) -> float:
    return len(set(ranked[:k]) & targets) / len(targets) if targets else 0.0


class BM25Doc:
    """Per-impression BM25 over the candidate pool only."""

    def __init__(self, meta: pd.DataFrame, labels: dict[str, str]) -> None:
        self.meta = meta
        self.labels = labels
        self._cache: dict[str, list[str]] = {}

    def doc_tokens(self, nid: str) -> list[str]:
        nid = str(nid)
        if nid in self._cache:
            return self._cache[nid]
        if nid not in self.meta.index:
            self._cache[nid] = []
            return []
        m = self.meta.loc[nid]
        ents = m.get("entity_ids", [])
        if hasattr(ents, "tolist"):
            ents = ents.tolist()
        ent_s = " ".join(self.labels.get(str(e), str(e)) for e in (ents or []))
        text = " ".join(
            [
                clean_text(m.get("category", "")),
                clean_text(m.get("subcategory", "")),
                clean_text(m.get("title", "")),
                truncate_words(clean_text(m.get("abstract", "")), MAX_ABSTRACT_CHARS),
                ent_s,
            ]
        )
        t = toks(text)
        self._cache[nid] = t
        return t

    def scores(self, query: str, cand_ids: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        docs = [self.doc_tokens(c) for c in cand_ids]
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


def znorm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.std() < 1e-9:
        return np.zeros_like(x)
    return (x - x.mean()) / x.std()


def sample_balanced(val_paths: list[str], per_intent: int, seed: int = 42) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in val_paths]
    df = pd.concat(frames, ignore_index=True)

    def intent_of(rm):
        gt = rm["ground_truth"] if isinstance(rm, dict) else rm
        g = json.loads(gt) if isinstance(gt, str) else gt
        return g["intent"]

    df["_intent"] = df["reward_model"].map(intent_of)
    picks = []
    rng = np.random.default_rng(seed)
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        n = min(per_intent, len(sub))
        idx = rng.choice(sub.index.to_numpy(), size=n, replace=False)
        picks.append(df.loc[idx])
    out = pd.concat(picks, ignore_index=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val-glob", default="data/processed/mind_candidate_aware_intent_next1/val-*.parquet")
    ap.add_argument("--per-intent", type=int, default=256)
    ap.add_argument("--out", default="reports/mind_candidate_aware_retrieval_sweep.md")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    args = ap.parse_args()

    val_paths = sorted(str(p) for p in Path().glob(args.val_glob))
    print(f"val shards: {val_paths}")
    sample = sample_balanced(val_paths, args.per_intent)
    print(f"sampled rows: {len(sample)} — {Counter(sample['_intent'])}")

    # ---- generate greedy queries with vLLM ----
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    prompts = []
    for _, r in sample.iterrows():
        msgs = [dict(m) for m in r["prompt"]]
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompts.append(text)

    llm = LLM(
        model=args.checkpoint,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=9600,
        enforce_eager=True,
        tensor_parallel_size=1,
    )
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_new_tokens)
    gen = llm.generate(prompts, sp)
    queries = [parse_query(g.outputs[0].text) for g in gen]
    del llm

    # ---- offline retrieval sweep ----
    cfg = load_config()
    labels = load_entity_labels(cfg)
    meta = default_news_meta().set_index("news_id")
    bm25 = BM25Doc(meta, labels)
    cache = NewsEmbeddingCache()
    client = EmbeddingClient()

    # batch-embed all queries
    valid = [(i, q) for i, q in enumerate(queries) if q]
    q_embs: dict[int, np.ndarray] = {}
    B = 64
    for s in range(0, len(valid), B):
        chunk = valid[s : s + B]
        embs = client.embed([query_input(q) for _, q in chunk])
        for (i, _), e in zip(chunk, embs):
            q_embs[i] = e.astype(np.float32)

    alphas = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]  # weight on BM25 in z-space (dense weight = 1)
    # metrics[intent][alpha] -> list of ndcg
    ndcg_by = {it: defaultdict(list) for it in INTENTS}
    recall5_by = {it: defaultdict(list) for it in INTENTS}
    parse_fail = Counter()
    pool_sizes = defaultdict(list)

    for i, (_, r) in enumerate(sample.iterrows()):
        intent = r["_intent"]
        gt = r["reward_model"]["ground_truth"]
        g = json.loads(gt) if isinstance(gt, str) else gt
        cand = [str(x) for x in g["candidate_items"]]
        targets = set(str(x) for x in g["target_items"])
        ids, emb = cache.get(cand)
        t = targets & set(ids)
        if not ids or not t:
            continue
        pool_sizes[intent].append(len(ids))
        q = queries[i]
        if not q or i not in q_embs:
            parse_fail[intent] += 1
            # failed parse ranks nothing -> ndcg 0 for all alphas
            for a in alphas:
                ndcg_by[intent][a].append(0.0)
                recall5_by[intent][a].append(0.0)
            continue
        dense = emb @ q_embs[i]
        bm = bm25.scores(q, ids)
        dn, bn = znorm(dense), znorm(bm)
        for a in alphas:
            fused = dn + a * bn if a < 1.0 else bn  # a=1.0 -> pure BM25
            if a == 0.0:
                fused = dn
            order = np.argsort(-fused, kind="mergesort")
            ranked = [ids[j] for j in order]
            ndcg_by[intent][a].append(ndcg(ranked, t, 10))
            recall5_by[intent][a].append(recall(ranked, t, 5))

    # ---- aggregate + pick best alpha per intent ----
    lines = []
    def w(s=""):
        lines.append(s)

    w(f"# Candidate-Aware Retrieval Sweep — dense vs BM25 vs hybrid")
    w()
    w(f"- Checkpoint: `{args.checkpoint}`")
    w(f"- Val sample: {len(sample)} rows ({args.per_intent}/intent from natural distribution), greedy decode")
    w(f"- BM25 fused in z-normalized space: `score = dense_z + alpha * bm25_z` (alpha=0 → dense only, alpha=1.0 → pure BM25)")
    w()
    w("## NDCG@10 by intent and fusion weight")
    w()
    header = "| intent | " + " | ".join(f"a={a}" for a in alphas) + " | best a | parse-fail |"
    w(header)
    w("|" + "---|" * (len(alphas) + 3))
    best_alpha = {}
    macro = defaultdict(list)
    for it in INTENTS:
        row_vals = [np.mean(ndcg_by[it][a]) for a in alphas]
        for a, v in zip(alphas, row_vals):
            macro[a].append(v)
        ba = alphas[int(np.argmax(row_vals))]
        best_alpha[it] = ba
        n = len(ndcg_by[it][alphas[0]])
        pf = parse_fail[it]
        w(f"| {it} | " + " | ".join(f"{v:.4f}" for v in row_vals) + f" | **{ba}** | {pf}/{n} |")
    macro_vals = [np.mean(macro[a]) for a in alphas]
    w(f"| **MACRO** | " + " | ".join(f"{v:.4f}" for v in macro_vals) + f" | — | — |")
    w()

    # per-intent best hybrid vs dense-only macro
    dense_macro = np.mean([np.mean(ndcg_by[it][0.0]) for it in INTENTS])
    best_hybrid_macro = np.mean([np.mean(ndcg_by[it][best_alpha[it]]) for it in INTENTS])
    uniform_best = alphas[int(np.argmax(macro_vals))]
    uniform_macro = macro_vals[int(np.argmax(macro_vals))]
    w("## Summary")
    w()
    w(f"- Dense-only macro NDCG@10: **{dense_macro:.4f}**")
    w(f"- Best uniform alpha={uniform_best} macro: **{uniform_macro:.4f}**")
    w(f"- Best **per-intent** hybrid macro: **{best_hybrid_macro:.4f}**  (gain {best_hybrid_macro-dense_macro:+.4f})")
    w()
    w("Per-intent chosen fusion weights (BM25 weight on top of dense=1):")
    for it in INTENTS:
        w(f"- {it}: alpha={best_alpha[it]}  (pool median {int(np.median(pool_sizes[it])) if pool_sizes[it] else 0})")
    w()

    # Recall@5 at chosen alphas
    w("## Recall@5 at chosen per-intent alpha")
    w()
    for it in INTENTS:
        a = best_alpha[it]
        w(f"- {it}: {np.mean(recall5_by[it][a]):.4f}")
    w()

    Path(args.out).write_text("\n".join(lines))
    result = {
        "checkpoint": args.checkpoint,
        "per_intent": args.per_intent,
        "dense_macro": dense_macro,
        "best_per_intent_macro": best_hybrid_macro,
        "best_alpha": best_alpha,
        "alphas": alphas,
        "ndcg_by_intent": {it: {str(a): float(np.mean(ndcg_by[it][a])) for a in alphas} for it in INTENTS},
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(result, indent=2))
    print("\n".join(lines))
    print(f"\nwrote {args.out} and {Path(args.out).with_suffix('.json')}")


if __name__ == "__main__":
    main()
