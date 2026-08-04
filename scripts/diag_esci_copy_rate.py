"""Why are ESCI exact/substitute tied with the raw search query?

Two candidate explanations, and they have different implications:
  (a) the trained policy converged to *copying* the query, so the two systems issue nearly the same
      retrieval string and the tie is definitional; or
  (b) it writes something different that happens to score the same on average, winning some queries
      and losing others.

This measures which. Per intent: how often the generation is a normalized copy of the raw query,
token-level Jaccard against it, cosine similarity of the two embeddings, and a paired per-query
NDCG@10 comparison (win/tie/loss counts), which (b) would show as a large win+loss mass.
"""
from __future__ import annotations

import argparse, json, re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from esci_qwen_embedding import CatalogEmbeddings, EmbeddingClient, query_input
from eval_esci_multi_intent import INTENTS, ndcg_at_k, parse_query

NORM = re.compile(r"[^a-z0-9]+")


def norm(s: str) -> str:
    return NORM.sub(" ", (s or "").lower()).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-glob", default="data/processed/esci_multi_intent/test-*.parquet")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--gpu-mem", type=float, default=0.17)
    ap.add_argument("--max-model-len", type=int, default=1536)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    df["_qid"] = df["extra_info"].map(lambda v: v["query_id"])
    rng = np.random.default_rng(42)
    qids = np.asarray(sorted(df["_qid"].unique()))
    pick = set(rng.choice(qids, size=min(args.n, len(qids)), replace=False).tolist())
    sample = df[df["_qid"].isin(pick)].reset_index(drop=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for _, r in sample.iterrows()]
    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, enforce_eager=True, tensor_parallel_size=1)
    gen = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    del llm
    produced = [parse_query(g.outputs[0].text) for g in gen]

    catalog = CatalogEmbeddings()
    client = EmbeddingClient()
    emb = np.asarray(catalog.embeddings, dtype=np.float32)
    raws = [json.loads(r["reward_model"]["ground_truth"])["query"] for _, r in sample.iterrows()]
    unique = sorted({t for t in produced + raws if t})
    vec: dict[str, np.ndarray] = {}
    for start in range(0, len(unique), 64):
        chunk = unique[start:start + 64]
        for text, v in zip(chunk, client.embed([query_input(t) for t in chunk])):
            vec[text] = np.asarray(v, dtype=np.float32)

    stat: dict[str, dict] = {it: defaultdict(list) for it in INTENTS}
    for i, (_, row) in enumerate(sample.iterrows()):
        it = row["_intent"]
        gt = json.loads(row["reward_model"]["ground_truth"])
        rows = catalog.rows_for(gt["positives"])
        g, raw = produced[i], gt["query"]
        s = stat[it]
        s["copy"].append(1.0 if norm(g) == norm(raw) else 0.0)
        a, b = set(norm(g).split()), set(norm(raw).split())
        s["jac"].append(len(a & b) / max(1, len(a | b)))
        s["contains"].append(1.0 if b and b <= a else 0.0)  # generation keeps every raw token
        gv, rv = vec.get(g), vec.get(raw)
        if gv is not None and rv is not None:
            s["cos"].append(float(gv @ rv / (np.linalg.norm(gv) * np.linalg.norm(rv))))
        if rows.size == 0:
            continue
        nds = {}
        for name, v in (("ours", gv), ("raw", rv)):
            if v is None:
                nds[name] = 0.0; continue
            sc = emb @ v
            ranks = np.sort(1 + np.count_nonzero(sc[None, :] > sc[rows][:, None], axis=1))
            nds[name] = ndcg_at_k(ranks, int(ranks.size), 10)
        d = nds["ours"] - nds["raw"]
        s["delta"].append(d)
        s["win"].append(1.0 if d > 1e-9 else 0.0)
        s["loss"].append(1.0 if d < -1e-9 else 0.0)
        s["tie"].append(1.0 if abs(d) <= 1e-9 else 0.0)

    lines = [f"# ESCI: is the exact/substitute tie a copy, or a coincidence? ({args.checkpoint})", "",
             f"{len(pick)} test queries. `copy` = generation is a normalized string copy of the raw query; "
             "`raw⊆gen` = generation keeps every raw token; `cos` = cosine between the two query "
             "embeddings; win/tie/loss = paired per-query NDCG@10, ours vs raw.", "",
             "| intent | copy | raw⊆gen | Jaccard | cos | ΔN@10 | win | tie | loss |",
             "|---|---|---|---|---|---|---|---|---|"]
    for it in INTENTS:
        s = stat[it]
        lines.append(f"| {it} | {np.mean(s['copy']):.2f} | {np.mean(s['contains']):.2f} | "
                     f"{np.mean(s['jac']):.2f} | {np.mean(s['cos']):.3f} | "
                     f"{np.mean(s['delta']):+.4f} | {np.mean(s['win']):.2f} | "
                     f"{np.mean(s['tie']):.2f} | {np.mean(s['loss']):.2f} |")
    text = "\n".join(lines)
    Path(args.out).write_text(text + "\n")
    print(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
