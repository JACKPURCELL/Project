"""F5 — the deployment cost of treating path count as a design variable.

Single-request latency (batch size 1, one A100, greedy), because that is what a serving path sees;
throughput numbers would hide the m-fold generation cost behind batching.

Measured separately: generation, query embedding, catalogue retrieval, fusion. The m lanes are
timed as m sequential forwards — the honest worst case — and the parallel-lane figure is reported
beside it as `max` rather than `sum`, since a real deployment would issue them concurrently.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as C
import fusion as F

OUT = F.ROOT / "results/rebuttal/F5_latency"


def pct(x, q):
    return float(np.percentile(np.asarray(x), q))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="amazon", choices=list(C.TASKS))
    ap.add_argument("--n", type=int, default=64, help="requests to time")
    ap.add_argument("--intentq", required=True)
    ap.add_argument("--single", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--passes", type=int, default=1,
                    help="generation passes per request; 2 times the best-of-2 protocol, whose "
                         "second pass is sampled at temperature 0.8")
    args = ap.parse_args()
    task, intents = args.task, C.TASKS[args.task]["intents"]
    OUT.mkdir(parents=True, exist_ok=True)
    m = len(intents)

    sample, _ = C.sample_rows(task)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(sample), size=min(args.n, len(sample)), replace=False)
    rows = [sample.iloc[int(i)] for i in pick]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384)
    sp2 = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=384, seed=1)
    res = {}
    # The single-query baseline is one pass, as everywhere else; only INTENT-Q repeats.
    iq_modes = [("perintent", it, k) for k in range(args.passes) for it in intents]
    for label, ckpt, modes in (("single-query", args.single, [("singlemulti", None, 0)]),
                               ("INTENT-Q", args.intentq, iq_modes)):
        tok = AutoTokenizer.from_pretrained(ckpt)
        llm = LLM(model=ckpt, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
                  max_model_len=C.TASKS[task]["max_model_len"], enforce_eager=True,
                  tensor_parallel_size=1)
        per_lane, per_request = [], []
        for r in rows:
            tot = 0.0
            for mode, it, k in modes:
                p = tok.apply_chat_template(C.build_messages(task, r, mode, it),
                                            tokenize=False, add_generation_prompt=True)
                t = time.perf_counter()
                llm.generate([p], sp if k == 0 else sp2, use_tqdm=False)
                dt = time.perf_counter() - t
                per_lane.append(dt)
                tot += dt
            per_request.append(tot)
        res[label] = dict(lane_ms=per_lane, request_ms=per_request, n_lanes=len(modes))
        del llm
        torch.cuda.empty_cache()
        print(f"{label}: P50 {1000*pct(per_request,50):.0f} ms/request", flush=True)

    # embedding: one HTTP round trip per query
    client = C.embedding_client(task)
    qi = C.query_input(task)
    texts = [C.concat_context(task, r)[:400] if task != "esci" else C.ground_truth(r)["query"]
             for r in rows]
    emb_ms = []
    for t in texts:
        s = time.perf_counter()
        client.embed([qi(t)])
        emb_ms.append(time.perf_counter() - s)

    # retrieval + fusion
    ret_ms, fuse_ms = [], []
    if C.TASKS[task]["retrieval"] == "catalog":
        ids, cat_np = C.load_catalog(task)
        cat = torch.as_tensor(np.asarray(cat_np, dtype=np.float32)).cuda()
        q = torch.randn(1, cat.shape[1], device="cuda")
        for _ in range(5):
            torch.topk(q @ cat.T, 1000, dim=1)
        torch.cuda.synchronize()
        for _ in range(50):
            s = time.perf_counter()
            torch.topk(q @ cat.T, 1000, dim=1)
            torch.cuda.synchronize()
            ret_ms.append(time.perf_counter() - s)
        lists = [(np.random.default_rng(j).permutation(len(ids))[:1000],
                  np.linspace(1, 0, 1000).astype(np.float32)) for j in range(m)]
        for _ in range(50):
            s = time.perf_counter()
            F.fuse(lists, "rrf60", 1000)
            fuse_ms.append(time.perf_counter() - s)
        del cat

    g1 = res["single-query"]
    gm = res["INTENT-Q"]
    # Every generated query is embedded and retrieved with, so these scale with the number of
    # lanes actually issued: m per pass, and best-of-2 issues the lane set twice.
    lanes = m * args.passes
    e1, em_seq = pct(emb_ms, 50), lanes * pct(emb_ms, 50)
    r1 = pct(ret_ms, 50) if ret_ms else 0.0
    fu = pct(fuse_ms, 50) if fuse_ms else 0.0
    tot1 = pct(g1["request_ms"], 50) + e1 + r1
    totm_seq = pct(gm["request_ms"], 50) + em_seq + lanes * r1 + fu
    totm_par = pct(gm["lane_ms"], 50) + e1 + r1 + fu

    L = [f"# F5 — latency and cost: {task}", "",
         f"Single request, batch size 1, one A100, greedy, {len(rows)} timed requests. "
         f"m = {m} lanes x {args.passes} pass(es) = {lanes} generations per request. The "
         f"retriever is the shared TP=8 Qwen3-Embedding-4B service, so the "
         "embedding figure includes one HTTP round trip.", "",
         "| stage | single-query | INTENT-Q (m lanes, sequential) | INTENT-Q (m lanes, concurrent) |",
         "|---|---|---|---|",
         f"| generation P50 | {1000*pct(g1['request_ms'],50):.0f} ms | "
         f"{1000*pct(gm['request_ms'],50):.0f} ms | {1000*pct(gm['lane_ms'],50):.0f} ms |",
         f"| generation P95 | {1000*pct(g1['request_ms'],95):.0f} ms | "
         f"{1000*pct(gm['request_ms'],95):.0f} ms | {1000*pct(gm['lane_ms'],95):.0f} ms |",
         f"| query embedding P50 | {1000*e1:.1f} ms | {1000*em_seq:.1f} ms | {1000*e1:.1f} ms |",
         f"| catalogue retrieval P50 | {1000*r1:.2f} ms | {1000*lanes*r1:.2f} ms | {1000*r1:.2f} ms |",
         f"| fusion P50 | — | {1000*fu:.2f} ms | {1000*fu:.2f} ms |",
         f"| **total P50** | **{1000*tot1:.0f} ms** | **{1000*totm_seq:.0f} ms** "
         f"({totm_seq/max(1e-9,tot1):.2f}x) | **{1000*totm_par:.0f} ms** "
         f"({totm_par/max(1e-9,tot1):.2f}x) |", "",
         "Generation dominates: retrieval is a single dense matmul against a fully resident "
         f"index and costs {1000*r1:.2f} ms, fusion {1000*fu:.2f} ms. So the cost of the design "
         f"variable is essentially the {m}x 4B forward, which concurrency removes from latency but "
         "not from spend.", "",
         "**Read the multiplier as approximately mx, not as the exact ratio printed.** The two "
         "arms are different checkpoints, so a per-call difference between them rides on top of "
         "the m-fold lane count; the defensible claim is that sequential decomposition costs "
         "about m generations, and concurrency removes that from latency but not from spend.", "",
         "See G2/B3 for the cheaper alternative: one generation plus m retriever instructions, "
         "which pays the embedding and retrieval columns m times but the generation column once.", ""]
    (OUT / f"{task}.md").write_text("\n".join(L) + "\n")
    pd.DataFrame([dict(task=task, stage=k, single=v[0], intentq_seq=v[1], intentq_par=v[2])
                  for k, v in {"generation_p50_ms": (1000*pct(g1['request_ms'],50), 1000*pct(gm['request_ms'],50), 1000*pct(gm['lane_ms'],50)),
                               "embed_p50_ms": (1000*e1, 1000*em_seq, 1000*e1),
                               "retrieval_p50_ms": (1000*r1, 1000*m*r1, 1000*r1),
                               "fusion_p50_ms": (0.0, 1000*fu, 1000*fu),
                               "total_p50_ms": (1000*tot1, 1000*totm_seq, 1000*totm_par)}.items()]
                 ).to_csv(OUT / f"{task}.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
