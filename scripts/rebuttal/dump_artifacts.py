"""§0 of the rebuttal spec: persist the intermediate artefacts everything else reads.

For each sampled test row this generates **every** intent lane (not just the gold one), retrieves
with each, and writes the ranked evidence to disk. After this step A1/A2/A3, the C group, G3 and
G5 are pure offline arithmetic — no model, no retriever, no GPU.

Outputs, for `--out results/rebuttal/raw/<task>__<arm>`:
  `<out>.jsonl`     one record per (row, lane): query text, parse/truncation flags, target ids,
                    target global ranks, catalog size, and for pool tasks the whole pool ranking.
  `<out>.npz`       `qemb` (n, d) float16 query embeddings; for catalog tasks also `topk_idx`
                    (n, 1000) int32 and `topk_score` (n, 1000) float16.

Gate, not exit code: `--expect-macro` re-derives the published oracle macro from the dumped rows
and fails loudly if it drifts. A clean exit proves nothing on its own (HANDOFF §2c).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import common as C

TOPK = 1000


def build_lane_prompts(task: str, sample, mode: str, intents: list[str]):
    """(row_idx, lane) -> messages, deduplicated by exact prompt text.

    Amazon and MIND label one sample under several intents, so the same lane prompt recurs across
    rows; generating it once keeps the 4x lane fan-out from also paying a 1.3x duplicate-row cost.
    """
    jobs, uniq, order = [], {}, []
    lanes = intents if mode == "perintent" else ["single"]
    for i in range(len(sample)):
        row = sample.iloc[i]
        for lane in lanes:
            msgs = C.build_messages(task, row, mode, lane if mode == "perintent" else None)
            key = json.dumps(msgs, sort_keys=True)
            if key not in uniq:
                uniq[key] = len(order)
                order.append(msgs)
            jobs.append((i, lane, uniq[key]))
    return jobs, order


def generate(checkpoint: str, messages_list, max_model_len: int, gpu_mem: float,
             max_tokens: int, temperature: float, seed: int, n: int = 1, tp: int = 1,
             max_num_seqs: int = 0):
    """Returns `n` (text, truncated) pairs per prompt, flattened prompt-major.

    `max_num_seqs` caps vLLM's concurrency. It exists for Qwen3-30B-A3B, a 128-expert MoE that runs
    away into the token cap on most rows once a few hundred sequences are in flight: on identical
    prompts and identical settings, 0/128 hit the cap and 448/512 did, with queue depth the only
    difference. Greedy decoding is supposed to be batch-invariant, so this is a kernel defect —
    vLLM reports no tuned fused-MoE config for E=128,N=384 on A100 — and it is silent, since the
    runaway generations still parse often enough to look healthy. 0 keeps vLLM's default, which is
    what every dense-model run here uses.
    """
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(checkpoint)
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
               for m in messages_list]
    llm = LLM(model=checkpoint, dtype="bfloat16", gpu_memory_utilization=gpu_mem,
              max_model_len=max_model_len, enforce_eager=True, tensor_parallel_size=tp, seed=seed,
              **({"max_num_seqs": max_num_seqs} if max_num_seqs else {}))
    sp = SamplingParams(temperature=temperature, top_p=1.0 if temperature == 0 else 0.95,
                        max_tokens=max_tokens, n=n,
                        seed=seed if temperature > 0 else None)
    gen = llm.generate(prompts, sp)
    out = [(o.text, o.finish_reason == "length") for g in gen for o in g.outputs]
    del llm
    import gc

    import torch
    gc.collect()
    torch.cuda.empty_cache()
    return out


def retrieve_catalog(task: str, qemb: np.ndarray, need_rank_for: list[list[int]]):
    """Top-1000 + exact global ranks of the given catalog rows, batched on GPU."""
    import torch
    ids, emb = C.load_catalog(task)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # float32 on purpose: the published evaluators score in float32 numpy, and on a 44k/205k
    # catalog a float16 round-off moves ranks among near-ties — which would quietly break the
    # "does this reproduce the paper's macro" gate below.
    cat = torch.as_tensor(np.asarray(emb, dtype=np.float32)).to(dev)
    n = len(qemb)
    topk_idx = np.zeros((n, TOPK), dtype=np.int32)
    topk_score = np.zeros((n, TOPK), dtype=np.float16)
    ranks: list[list[int]] = []
    B = 256
    for s in range(0, n, B):
        q = torch.as_tensor(qemb[s:s + B]).to(dev)
        scf = q @ cat.T                                    # (b, |catalog|)
        v, ix = torch.topk(scf, TOPK, dim=1)
        topk_idx[s:s + B] = ix.cpu().numpy().astype(np.int32)
        topk_score[s:s + B] = v.cpu().numpy().astype(np.float16)
        for j in range(q.shape[0]):
            rows = need_rank_for[s + j]
            if not rows:
                ranks.append([])
                continue
            t = torch.as_tensor(rows, device=dev, dtype=torch.long)
            pos = scf[j].index_select(0, t)
            r = 1 + (scf[j].unsqueeze(0) > pos.unsqueeze(1)).sum(dim=1)
            ranks.append(r.cpu().numpy().astype(int).tolist())
        del scf, q
    del cat
    torch.cuda.empty_cache()
    return ids, topk_idx, topk_score, ranks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--arm", required=True, help="arm name recorded in every record")
    ap.add_argument("--mode", required=True,
                    choices=["perintent", "single", "singlemulti", "raw", "concat",
                             "tempmulti", "decompose", "multiquery", "esci_trivial"])
    ap.add_argument("--n-lanes", type=int, default=0,
                    help="tempmulti/decompose: how many paths (0 = one per intent)")
    ap.add_argument("--checkpoint", default=C.BASE_MODEL)
    ap.add_argument("--per-intent", type=int, default=0, help="0 = the published protocol size")
    ap.add_argument("--test-glob", default="")
    ap.add_argument("--out", required=True, help="path stem; .jsonl and .npz are appended")
    ap.add_argument("--gpu-mem", type=float, default=0.40)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (B2 runs 3 of these)")
    ap.add_argument("--max-num-seqs", type=int, default=0,
                    help="cap vLLM concurrency; see generate(). 0 = vLLM default")
    ap.add_argument("--tp", type=int, default=1, help="vLLM tensor-parallel size")
    ap.add_argument("--limit", type=int, default=0, help="pilot: cap the sampled rows")
    ap.add_argument("--expect-macro", type=float, default=0.0,
                    help="published oracle macro; a >0.005 drift is reported as a FAILED GATE")
    args = ap.parse_args()

    t0 = time.time()
    cfg = C.TASKS[args.task]
    intents = cfg["intents"]
    sample, true_freq = C.sample_rows(args.task, args.per_intent or None,
                                      test_glob=args.test_glob or None)
    if args.limit:
        sample = sample.iloc[:args.limit].reset_index(drop=True)
    print(f"[{args.task}/{args.arm}] {len(sample)} rows; intents {dict(sample['_intent'].value_counts())}",
          flush=True)

    # ---- queries -------------------------------------------------------------------
    if args.mode in ("raw", "concat"):
        # No generation at all: ESCI reuses the shopper's own search query, Amazon and MIND
        # concatenate the raw context blocks. This is the floor every generated arm must beat.
        if args.mode == "raw" and C.family(args.task) != "esci":
            raise SystemExit("--mode raw only exists for ESCI (the shopper's own search query)")
        jobs = [(i, "single", i) for i in range(len(sample))]
        queries = [C.concat_context(args.task, sample.iloc[i]) if args.mode == "concat"
                   else C.ground_truth(sample.iloc[i])["query"] for i in range(len(sample))]
        trunc = [False] * len(queries)
    elif args.mode == "tempmulti":
        # B2 — m independent temperature samples from the ONE single-query prompt. Multiple
        # retrieval paths carrying zero intent information: the weakest possible decomposition
        # control, and the floor G4 has to clear to count as a real baseline.
        m = args.n_lanes or len(intents)
        jobs0, msgs = build_lane_prompts(args.task, sample, "singlemulti", intents)
        gen = generate(args.checkpoint, msgs, cfg["max_model_len"], args.gpu_mem,
                       args.max_tokens, args.temperature or 1.0, args.seed, n=m, tp=args.tp, max_num_seqs=args.max_num_seqs)
        queries = [C.parse_query(args.task, t) for t, _ in gen]
        trunc = [tr for _, tr in gen]
        jobs = [(i, f"t{j}", gi * m + j) for (i, _lane, gi) in jobs0 for j in range(m)]
        print(f"  {len(jobs)} (row,path) pairs from {len(msgs)} prompts x {m} samples "
              f"@T={args.temperature or 1.0}", flush=True)
    elif args.mode == "decompose":
        # G4 — one generation emitting m taxonomy-free aspect queries.
        m = args.n_lanes or len(intents)
        uniq, order, jobs0 = {}, [], []
        for i in range(len(sample)):
            msgs_i = C.build_g4_messages(args.task, sample.iloc[i], m)
            key = json.dumps(msgs_i, sort_keys=True)
            if key not in uniq:
                uniq[key] = len(order)
                order.append(msgs_i)
            jobs0.append((i, uniq[key]))
        gen = generate(args.checkpoint, order, cfg["max_model_len"], args.gpu_mem,
                       max(args.max_tokens, 768), args.temperature, args.seed, tp=args.tp, max_num_seqs=args.max_num_seqs)
        lists = [C.parse_query_list(t, m) for t, _ in gen]
        queries = [q for lst in lists for q in lst]
        trunc = [tr for (_, tr) in gen for _ in range(m)]
        jobs = [(i, f"f{j}", gi * m + j) for (i, gi) in jobs0 for j in range(m)]
        print(f"  {len(order)} decomposition generations -> {m} paths each; "
              f"complete lists {sum(1 for l in lists if all(l))}/{len(lists)}", flush=True)
    elif args.mode == "multiquery":
        # MultiQuery-RL — the trained taxonomy-free arm. Same shape as `decompose`, but prompted
        # and parsed with the line contract the policy was trained on; scoring it with the G4 JSON
        # contract would measure prompt mismatch instead of the arm.
        m = args.n_lanes or len(intents)
        uniq, order, jobs0 = {}, [], []
        for i in range(len(sample)):
            msgs_i = C.build_multiquery_messages(args.task, sample.iloc[i], m)
            key = json.dumps(msgs_i, sort_keys=True)
            if key not in uniq:
                uniq[key] = len(order)
                order.append(msgs_i)
            jobs0.append((i, uniq[key]))
        gen = generate(args.checkpoint, order, cfg["max_model_len"], args.gpu_mem,
                       max(args.max_tokens, 1024), args.temperature, args.seed, tp=args.tp,
                       max_num_seqs=args.max_num_seqs)
        # parse_multiquery never pads, so the true completion rate is visible; the flat lane index
        # below still needs m slots per row, and an unfilled lane stays empty.
        raw_lists = [C.parse_multiquery(t, m) for t, _ in gen]
        lists = [lst + [""] * (m - len(lst)) for lst in raw_lists]
        queries = [q for lst in lists for q in lst]
        trunc = [tr for (_, tr) in gen for _ in range(m)]
        jobs = [(i, f"f{j}", gi * m + j) for (i, gi) in jobs0 for j in range(m)]
        print(f"  {len(order)} multiquery generations -> {m} lanes each; "
              f"complete lists {sum(1 for l in raw_lists if len(l) == m)}/{len(raw_lists)}",
              flush=True)
    elif args.mode == "esci_trivial":
        # B5 — no RL at all: Exact and Substitute reuse the raw query verbatim (which is what
        # §8.1 says the trained policy learned to do), Complement is one base-model rewrite.
        if C.family(args.task) != "esci":
            raise SystemExit("--mode esci_trivial is ESCI-only")
        raws = [C.ground_truth(sample.iloc[i])["query"] for i in range(len(sample))]
        comp_rows = sorted({r for r in raws})
        msgs = [[{"role": "system", "content":
                  "You expand a shopping search query into a retrieval description for COMPANION "
                  "products: accessories, refills, parts, consumables and paired items that are "
                  "bought and used together with what the query asks for — never the queried item "
                  "itself.\n\nA frozen dense embedding retriever encodes your description and ranks "
                  "the whole catalogue, so write it the way a product listing reads: concrete "
                  "category, product type, materials, size, compatibility, brand where implied. "
                  "Return only one valid JSON object inside <answer> tags."},
                 {"role": "user", "content":
                  f'[SEARCH QUERY]\n{q}\n\n[OUTPUT]\nReturn exactly one JSON object inside <answer> '
                  f'tags with one string field:\n\n<answer>\n{{"query": "one companion-product '
                  f'retrieval description"}}\n</answer>'}]
                for q in comp_rows]
        gen = generate(args.checkpoint, msgs, cfg["max_model_len"], args.gpu_mem,
                       args.max_tokens, args.temperature, args.seed, tp=args.tp, max_num_seqs=args.max_num_seqs)
        comp = {q: C.parse_query(args.task, t) or q for q, (t, _) in zip(comp_rows, gen)}
        # Emit all three lanes for every row, so the pipeline is scorable both under oracle
        # routing (like the paper's table) and under A1's label-free fusion.
        queries, trunc, jobs = [], [], []
        for i in range(len(sample)):
            for lane in intents:
                jobs.append((i, lane, len(queries)))
                queries.append(comp[raws[i]] if lane == "complement" else raws[i])
                trunc.append(False)
        print(f"  trivial pipeline: {len(comp_rows)} complement rewrites, "
              f"exact/substitute verbatim", flush=True)
    else:
        jobs, msgs = build_lane_prompts(args.task, sample, args.mode, intents)
        print(f"  {len(jobs)} (row,lane) pairs -> {len(msgs)} unique generations", flush=True)
        gen = generate(args.checkpoint, msgs, cfg["max_model_len"], args.gpu_mem,
                       args.max_tokens, args.temperature, args.seed, tp=args.tp, max_num_seqs=args.max_num_seqs)
        queries = [C.parse_query(args.task, t) for t, _ in gen]
        trunc = [tr for _, tr in gen]
        print(f"  gen done in {time.time()-t0:.0f}s; parse rate "
              f"{sum(1 for q in queries if q)/max(1,len(queries)):.3f}", flush=True)

    # ---- embed ---------------------------------------------------------------------
    uniq_q = sorted({q for q in queries if q})
    vecs = C.embed_queries(args.task, uniq_q)
    vec_of = {t: v for t, v in zip(uniq_q, vecs)}
    dim = vecs.shape[1] if len(vecs) else 2560
    print(f"  embedded {len(uniq_q)} unique queries ({time.time()-t0:.0f}s)", flush=True)

    # ---- retrieve ------------------------------------------------------------------
    recs = []
    qemb = np.zeros((len(jobs), dim), dtype=np.float32)
    for n, (i, lane, gi) in enumerate(jobs):
        q = queries[gi]
        if q:
            qemb[n] = vec_of[q]

    if cfg["retrieval"] == "catalog":
        ids, id_index = C.load_catalog(args.task)[0], None
        id_index = {v: k for k, v in enumerate(ids.tolist())}
        need = []
        tgts = []
        for i, lane, gi in jobs:
            t = C.targets_of(args.task, sample.iloc[i])
            tgts.append(t)
            need.append([id_index[x] for x in t if x in id_index])
        _, topk_idx, topk_score, ranks = retrieve_catalog(args.task, qemb, need)
        for n, (i, lane, gi) in enumerate(jobs):
            row = sample.iloc[i]
            ok = bool(queries[gi])
            recs.append(dict(
                task=args.task, arm=args.arm, row_id=C.sample_key(args.task, row),
                gold_intent=row["_intent"], intent=lane, query_text=queries[gi],
                query_len_words=len(queries[gi].split()), parsed=ok, truncated=bool(trunc[gi]),
                target_ids=tgts[n],
                target_global_ranks=(ranks[n] if ok else [len(ids)] * len(need[n])),
                n_target_in_catalog=len(need[n]), catalog_size=int(len(ids)),
            ))
        np.savez_compressed(args.out + ".npz", qemb=qemb.astype(np.float16),
                            topk_idx=topk_idx, topk_score=topk_score)
    else:  # MIND: ranking is inside the impression's candidate pool
        from mind_qwen_embedding import NewsEmbeddingCache
        cache = NewsEmbeddingCache()
        for n, (i, lane, gi) in enumerate(jobs):
            row = sample.iloc[i]
            g = C.ground_truth(row)
            cand = [str(x) for x in g["candidate_items"]]
            tset = [str(x) for x in g["target_items"]]
            cids, cemb = cache.get(cand)
            ok = bool(queries[gi]) and len(cids) > 0
            if ok:
                sc = (cemb @ qemb[n]).astype(np.float32)
                order = np.argsort(-sc, kind="mergesort")
                ranked = [cids[j] for j in order]
                rank_of = {nid: r for r, nid in enumerate(ranked, 1)}
                scores = [round(float(sc[j]), 5) for j in order]
            else:
                ranked, rank_of, scores = cids, {}, []
            recs.append(dict(
                task=args.task, arm=args.arm, row_id=C.sample_key(args.task, row),
                gold_intent=row["_intent"], intent=lane, query_text=queries[gi],
                query_len_words=len(queries[gi].split()), parsed=bool(queries[gi]),
                truncated=bool(trunc[gi]), target_ids=tset,
                target_global_ranks=[rank_of.get(t, len(cids) + 1) for t in tset if t in cids],
                n_target_in_catalog=sum(1 for t in tset if t in cids),
                catalog_size=len(cids), pool_ranked=ranked, pool_scores=scores,
            ))
        np.savez_compressed(args.out + ".npz", qemb=qemb.astype(np.float16))

    Path(args.out + ".jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    print(f"wrote {args.out}.jsonl ({len(recs)} records) in {time.time()-t0:.0f}s", flush=True)

    # ---- gate: re-derive the published oracle macro ---------------------------------
    # Only meaningful when the arm's lanes ARE the intent taxonomy. `tempmulti` (t0…) and
    # `decompose` (f0…) have no gold lane to route to, so averaging over their lanes would print a
    # number that looks like a macro and is not one; those arms are scored in A1's Table B, which
    # fuses their lanes and reads no label at all.
    lane_names = {r["intent"] for r in recs}
    if not lane_names <= ({"single"} | set(intents)):
        print(f"\n(no oracle-routing gate for --mode {args.mode}: lanes "
              f"{sorted(lane_names)} are not the intent taxonomy)")
        return
    per_intent = {}
    for r in recs:
        if r["intent"] not in ("single", r["gold_intent"]):
            continue
        if r["n_target_in_catalog"] == 0:
            continue
        m = C.metrics_from_ranks(np.asarray(r["target_global_ranks"]), len(r["target_ids"]))
        per_intent.setdefault(r["gold_intent"], []).append(m["ndcg10"])
    macro = float(np.mean([np.mean(v) for v in per_intent.values()]))
    print("\n| intent | NDCG@10 | n |\n|---|---|---|")
    for it in intents:
        if it in per_intent:
            print(f"| {it} | {np.mean(per_intent[it]):.4f} | {len(per_intent[it])} |")
    print(f"| **MACRO (oracle routing)** | {macro:.4f} | |")
    if args.expect_macro:
        d = abs(macro - args.expect_macro)
        print(f"GATE: expected {args.expect_macro:.4f}, got {macro:.4f}, |d|={d:.4f} "
              f"-> {'OK' if d <= 0.005 else 'FAILED GATE'}")


if __name__ == "__main__":
    main()
