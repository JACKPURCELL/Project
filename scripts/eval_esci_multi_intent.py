"""ESCI multi-intent test-set eval — full-catalog (205k) retrieval, human-labelled intents.

Per intent (Exact / Substitute / Complement) the positives are the products a human annotator gave
that relation for the query; the other relations' products stay in the catalog as hard negatives.
Reports NDCG@{10,50,100,500} (binary relevance, ideal-DCG normalized) and Recall@k over positives.

Modes:
  --mode model    generate one description per (query, intent) with a policy checkpoint (greedy)
  --mode raw      retrieve with the shopper's raw search query (no generation) — the retriever-only
                  baseline, identical for all three intents
  --mode single   one blended description per query, scored against every intent's positives (H1)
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

from esci_qwen_embedding import CatalogEmbeddings, EmbeddingClient, query_input
from thinking_eval import parse_query_thinking, render_prompts, think_stats

INTENTS = ["exact", "substitute", "complement"]
KS = [10, 50, 100, 500]


def parse_query(text: str, mx: int = 220) -> str:
    raw = text or ""
    s = raw.find("<answer>")
    if s < 0:
        m = re.search(r'\{"query"\s*:\s*"(.*?)"', raw, re.S)
        v = m.group(1) if m else ""
    else:
        s += len("<answer>")
        e = raw.find("</answer>", s)
        b = raw[s:] if e < 0 else raw[s:e]
        try:
            v = json.loads(b.strip()).get("query", "")
        except Exception:  # noqa: BLE001
            m = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S)
            v = m.group(1) if m else ""
    if not isinstance(v, str):
        return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(w[:mx]) if len(w) > mx else v.strip()


def ndcg_at_k(ranks: np.ndarray, n_pos: int, k: int) -> float:
    hits = ranks[ranks <= k]
    if hits.size == 0:
        return 0.0
    dcg = float(np.sum(1.0 / np.log2(hits + 1.0)))
    ideal = sum(1.0 / math.log2(i + 2.0) for i in range(min(n_pos, k)))
    return dcg / ideal if ideal > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["model", "raw", "single"], default="model")
    ap.add_argument("--checkpoint", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--test-glob", default="data/processed/esci_multi_intent/test-*.parquet")
    ap.add_argument("--single-test-glob", default="data/processed/esci_single_query/test-*.parquet")
    ap.add_argument("--per-intent", type=int, default=400)
    ap.add_argument("--gpu-mem", type=float, default=0.40)
    ap.add_argument("--max-model-len", type=int, default=1536)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thinking", action="store_true",
                    help="induce a reasoning phase before the answer (see src/thinking_eval.py)")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="response budget; 0 = 384 normally, 2048 under --thinking")
    ap.add_argument("--dump-rows", default="",
                    help="write per-row JSONL {intent, truncated, parsed, ndcg10} so a later analysis "
                         "can restrict both arms to the same rows without re-generating")
    ap.add_argument("--think-parse", action="store_true",
                    help="parse the answer from after a reasoning trace WITHOUT injecting our own "
                         "instruction/prefix — for natively-thinking models whose template already "
                         "opens <think> (e.g. Qwen3-4B-Thinking-2507)")
    args = ap.parse_args()
    max_tokens = args.max_tokens or (2048 if args.thinking else 384)
    # Native thinkers get the plain prompt (their template opens <think> itself);
    # only the *parsing* has to skip the trace.
    think_parse = args.thinking or args.think_parse
    tstats = None

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    df["_qid"] = df["extra_info"].map(lambda v: v["query_id"])

    # Same queries for every intent, so the intents are strictly comparable.
    rng = np.random.default_rng(42)
    qids = np.asarray(sorted(df["_qid"].unique()))
    pick = set(rng.choice(qids, size=min(args.per_intent, len(qids)), replace=False).tolist())
    sample = df[df["_qid"].isin(pick)].reset_index(drop=True)
    print(f"sampled {len(sample)} rows over {len(pick)} queries: {Counter(sample['_intent'])}", flush=True)

    queries: list[str] = []
    trunc_for_sample: list[bool] = [False] * len(sample)
    if args.mode == "raw":
        queries = [json.loads(r["reward_model"]["ground_truth"])["query"] for _, r in sample.iterrows()]
    else:
        if args.mode == "single":
            single = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.single_test_glob))],
                               ignore_index=True)
            single["_qid"] = single["extra_info"].map(lambda v: v["query_id"])
            single = single[single["_qid"].isin(pick)].reset_index(drop=True)
            gen_rows = single
        else:
            gen_rows = sample
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(args.checkpoint)
        prompts = render_prompts(tok, [r for _, r in gen_rows.iterrows()], args.thinking)
        # ESCI prompts are short (~1.5k), but a 2048-token trace still needs room in the window.
        mml = max(args.max_model_len, 4096) if think_parse else args.max_model_len
        llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
                  max_model_len=mml, enforce_eager=True, tensor_parallel_size=1)
        gen = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens))
        tstats = think_stats(gen)
        trunc_by_row = [g.outputs[0].finish_reason == "length" for g in gen]
        print(f"gen stats: {tstats}", flush=True)
        del llm
        # Under --thinking the answer follows a reasoning trace that may quote draft queries.
        produced = [parse_query_thinking(g.outputs[0].text) if think_parse
                    else parse_query(g.outputs[0].text) for g in gen]
        if args.mode == "single":
            by_qid = dict(zip(gen_rows["_qid"].tolist(), produced))
            queries = [by_qid.get(q, "") for q in sample["_qid"]]
            trunc_qid = dict(zip(gen_rows["_qid"].tolist(), trunc_by_row))
            trunc_for_sample = [bool(trunc_qid.get(q, False)) for q in sample["_qid"]]
        else:
            queries = produced
            trunc_for_sample = list(trunc_by_row)

    catalog = CatalogEmbeddings()
    client = EmbeddingClient()
    embeddings = np.asarray(catalog.embeddings, dtype=np.float32)
    # One embedding per distinct description (the single-query mode repeats each 3x).
    unique = sorted({q for q in queries if q})
    vectors: dict[str, np.ndarray] = {}
    for start in range(0, len(unique), 64):
        chunk = unique[start:start + 64]
        for text, vec in zip(chunk, client.embed([query_input(t) for t in chunk])):
            vectors[text] = np.asarray(vec, dtype=np.float32)

    nd = {it: defaultdict(list) for it in INTENTS}
    rc = {it: defaultdict(list) for it in INTENTS}
    rows_out = []
    best_ranks: dict[str, list[int]] = defaultdict(list)
    parse_ok: dict[str, list[float]] = defaultdict(list)
    qlen: dict[str, list[int]] = defaultdict(list)

    for i, (_, row) in enumerate(sample.iterrows()):
        intent = row["_intent"]
        gt = json.loads(row["reward_model"]["ground_truth"])
        rows = catalog.rows_for(gt["positives"])
        parse_ok[intent].append(1.0 if queries[i] else 0.0)
        if rows.size == 0:
            continue
        vec = vectors.get(queries[i])
        if vec is None:
            for k in KS:
                nd[intent][k].append(0.0)
                rc[intent][k].append(0.0)
            best_ranks[intent].append(len(embeddings))
            rows_out.append(dict(i=i, intent=intent, truncated=trunc_for_sample[i],
                                 parsed=False, ndcg10=0.0))
            continue
        qlen[intent].append(len(queries[i].split()))
        scores = embeddings @ vec
        pos_scores = scores[rows]
        ranks = np.sort(1 + np.count_nonzero(scores[None, :] > pos_scores[:, None], axis=1))
        n_pos = int(ranks.size)
        best_ranks[intent].append(int(ranks[0]))
        for k in KS:
            nd[intent][k].append(ndcg_at_k(ranks, n_pos, k))
            rc[intent][k].append(float(np.mean(ranks <= k)))
        rows_out.append(dict(i=i, intent=intent, truncated=trunc_for_sample[i], parsed=True,
                             ndcg10=nd[intent][10][-1]))

    lines = [f"# ESCI multi-intent test eval — {args.label or f'{args.mode}:{args.checkpoint}'}", "",
             f"- mode `{args.mode}`, {len(pick)} test queries x {len(INTENTS)} intents, "
             f"full {len(embeddings):,}-product catalog, greedy decoding",
             "- NDCG@k: binary relevance over the human-labelled positives of THAT intent "
             "(other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.",
             f"- Thinking: **{'induced' if args.thinking else ('native' if args.think_parse else 'off')}**, max_tokens={max_tokens}"
             + (f"; traces mean {tstats['out_tok_mean']:.0f} tok (max {tstats['out_tok_max']}), "
                f"truncated {tstats['truncated']}/{tstats['n']}, "
                f"kept `<answer>` {tstats['has_answer']}/{tstats['n']}" if think_parse and tstats else ""),
             "",
             "| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    macro = {k: [] for k in KS}
    for intent in INTENTS:
        if not best_ranks[intent]:
            continue
        for k in KS:
            macro[k].append(float(np.mean(nd[intent][k])))
        lines.append(
            f"| {intent} | {np.mean(nd[intent][10]):.4f} | {np.mean(nd[intent][50]):.4f} | "
            f"{np.mean(nd[intent][100]):.4f} | {np.mean(nd[intent][500]):.4f} | "
            f"{np.mean(rc[intent][10]):.3f} | {np.mean(rc[intent][100]):.3f} | {np.mean(rc[intent][500]):.3f} | "
            f"{np.median(best_ranks[intent]):.0f} | {np.mean(parse_ok[intent]):.2f} | "
            f"{np.mean(qlen[intent]) if qlen[intent] else 0:.0f} | {len(best_ranks[intent])} |")
    lines.append(f"| **MACRO** | {np.mean(macro[10]):.4f} | {np.mean(macro[50]):.4f} | "
                 f"{np.mean(macro[100]):.4f} | {np.mean(macro[500]):.4f} | | | | | | | |")
    text = "\n".join(lines)
    if args.dump_rows:
        Path(args.dump_rows).write_text("\n".join(json.dumps(r) for r in rows_out) + "\n")
        print(f"wrote {args.dump_rows} ({len(rows_out)} rows)")
    Path(args.out).write_text(text + "\n")
    print(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
