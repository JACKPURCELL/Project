"""Is MIND's decomposition penalty caused by showing the model the candidate pool?

Under the main-table protocol (oracle-routed macro) decomposition is *negative* on MIND — −0.0134
under Qwen3-Embedding-4B and −0.0081 under BLAIR, consistent across retrievers, so not noise. That
is the one main task where the central claim fails, and a reviewer will ask why.

The suspicion is on the input side, not the retrieval side. MIND's prompt spends 52% of its
characters (8,955 of 17,087) listing the 36 candidate articles — with the answer among them. That
turns the task into "pick one of these and describe it", while every other dataset asks the model to
infer a target it cannot see. When the answer is visible one query already points at it and four
lanes can only split the probability mass; when it is hidden, lanes have something to disagree
about. If that is the mechanism, removing the candidate block should flip the sign of the margin.

So this runs the full 2x2 — {per-intent, single-query} x {candidates shown, candidates hidden} —
over one fixed set of impressions, in one model load, so all four cells share rows and decoding.

Only the candidate block is removed. Retrieval still ranks inside the impression pool and the
ground truth is untouched, so the *task* is identical across the two columns; what changes is
whether the prompt contains the answer key. The remaining context still carries the day's news:
measured on 1,500 test rows, the target's category appears in the session/trending/zeitgeist blocks
94.7% of the time and its title words overlap them 77.5% of the time, so the model is not being
asked to guess November 2019 out of pretraining.

The hidden-candidate prompt is produced here by a regex strip rather than read from a prebuilt
dataset. That is verified, not assumed: the strip reproduces `data/processed/mind_nocand` on
300/300 shared rows.

Both protocols are reported. `MACRO` is the paper's oracle-routed number (score each active intent's
lane, average over intents; the single arm's one score is credited to each of that impression's
active intents so the two arms average over the same intent mix). `A1` is the label-free protocol
(fuse all active lanes into one list, no label read at scoring time).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

MULTI = "mind_candidate_aware_intent_next1_session_v5"
SINGLE = "mind_single_query_next1"
BASE = "Qwen/Qwen3-4B-Instruct-2507"

CAND_BLOCK = re.compile(r"\[CURRENT IMPRESSION CANDIDATES\].*?(?=\n\[)", re.S)


def strip_candidates(user_msg: str) -> str:
    """Remove the candidate listing and nothing else. Verified against mind_nocand, 300/300."""
    return CAND_BLOCK.sub("", user_msg).replace("\n\n\n", "\n\n")


def ndcg_at_k(ranks: np.ndarray, k: int) -> float:
    hits = ranks[ranks <= k]
    if hits.size == 0:
        return 0.0
    dcg = float(np.sum(1.0 / np.log2(hits + 1.0)))
    ideal = sum(1.0 / math.log2(i + 2.0) for i in range(min(len(ranks), k)))
    return dcg / ideal if ideal > 0 else 0.0


def parse(t: str) -> str:
    m = re.search(r"<answer>(.*?)</answer>", t or "", re.S)
    blob = m.group(1) if m else (t or "")
    m2 = re.search(r"\{.*\}", blob, re.S)
    if not m2:
        return ""
    try:
        q = json.loads(m2.group(0)).get("query", "")
    except Exception:  # noqa: BLE001
        m3 = re.search(r'"query"\s*:\s*"(.*?)"', blob, re.S)
        q = m3.group(1) if m3 else ""
    return " ".join(str(q).split())


def load(name: str) -> pd.DataFrame:
    fs = sorted(glob.glob(str(ROOT / f"data/processed/{name}/test-*.parquet")))
    if not fs:
        raise SystemExit(f"no test parquet under {name}")
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df["imp"] = df["extra_info"].apply(lambda e: str(e["impression_id"]))
    df["intent"] = df["extra_info"].apply(lambda e: e.get("intent"))
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=BASE)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-impressions", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fusion", default="rrf60")
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    # The candidate block alone runs to ~8.8k tokens on the longest impressions, so the
    # with-candidates arm needs well over the 8k this was first given.
    ap.add_argument("--max-model-len", type=int, default=16384)
    a = ap.parse_args()

    multi, single = load(MULTI), load(SINGLE)
    shared = sorted(set(multi["imp"]) & set(single["imp"]))
    rng = np.random.RandomState(a.seed)
    keep = set(np.asarray(shared)[np.sort(rng.permutation(len(shared))[:a.n_impressions])].tolist())
    multi = multi[multi["imp"].isin(keep)].reset_index(drop=True)
    single = single[single["imp"].isin(keep)].drop_duplicates("imp").reset_index(drop=True)
    print(f"{len(keep):,} impressions | {len(multi):,} intent rows "
          f"({len(multi)/len(keep):.2f} lanes each) | {multi.intent.value_counts().to_dict()}",
          flush=True)

    # (arm, candidates) x rows -> one flat generation list
    jobs, msgs = [], []
    for arm, df in (("perintent", multi), ("single", single)):
        for i in range(len(df)):
            m = [dict(x) for x in df["prompt"].iloc[i]]
            for cand in (True, False):
                mm = [dict(x) for x in m]
                if not cand:
                    mm[-1]["content"] = strip_candidates(mm[-1]["content"])
                jobs.append((arm, i, cand))
                msgs.append(mm)
    print(f"{len(msgs):,} generations", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    llm = LLM(model=a.checkpoint, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_model_len, enforce_eager=True, seed=a.seed)
    gen = llm.generate([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                        for m in msgs], SamplingParams(temperature=0.0, max_tokens=400))
    queries = [parse(g.outputs[0].text) for g in gen]
    del llm
    print(f"parse {np.mean([bool(q) for q in queries]):.3f}", flush=True)

    import torch

    import fusion as F
    from mind_qwen_embedding import EmbeddingClient, query_input
    idx = ROOT / "data/processed/mind_qwen3_embedding_4b"
    ids = [str(x) for x in np.load(idx / "news_ids.npy", allow_pickle=True).tolist()]
    pos = {x: i for i, x in enumerate(ids)}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Dt = torch.from_numpy(np.asarray(np.load(idx / "news_embeddings.npy", mmap_mode="r"),
                                     dtype=np.float32)).to(dev)

    cli = EmbeddingClient()
    live = [i for i, q in enumerate(queries) if q]
    qe = np.concatenate([cli.embed([query_input(queries[i]) for i in live[b:b + 128]])
                         for b in range(0, len(live), 128)])

    gt = {("perintent", i): json.loads(multi["reward_model"].iloc[i]["ground_truth"])
          for i in range(len(multi))}
    gt.update({("single", i): json.loads(single["reward_model"].iloc[i]["ground_truth"])
               for i in range(len(single))})

    # Per generation: the candidate pool's scores, kept so lanes of one impression can be fused.
    lane_scores: dict[int, tuple[list[str], np.ndarray]] = {}
    for b in range(0, len(live), 128):
        Q = torch.from_numpy(qe[b:b + 128]).to(dev, torch.float32)
        S = Q @ Dt.T
        for j, i in enumerate(live[b:b + 128]):
            arm, r, _ = jobs[i]
            g = gt[(arm, r)]
            pool = [str(x) for x in (g.get("candidate_items") or []) if str(x) in pos]
            if not pool:
                continue
            pi = torch.tensor([pos[x] for x in pool], device=dev)
            lane_scores[i] = (pool, S[j][pi].float().cpu().numpy())
        del S
        if (b // 128) % 10 == 0:
            print(f"  ranked {min(b+128, len(live)):,}/{len(live):,}", flush=True)

    def ndcg_from(pool: list[str], sc: np.ndarray, targets: list[str], k: int) -> float:
        tg = [t for t in targets if t in set(pool)]
        if not tg:
            return 0.0
        order = {x: i for i, x in enumerate(pool)}
        r = np.sort(np.array([1 + int((sc > sc[order[t]]).sum()) for t in tg]))
        return ndcg_at_k(r, k)

    by_imp_lane: dict[tuple[str, bool], dict] = {}
    for i, (arm, r, cand) in enumerate(jobs):
        if arm != "perintent":
            continue
        by_imp_lane.setdefault((multi["imp"].iloc[r], cand), {})[multi["intent"].iloc[r]] = i

    single_row = {single["imp"].iloc[i]: i for i in range(len(single))}
    rows = []
    for imp in sorted(keep):
        si = single_row.get(imp)
        if si is None:
            continue
        rec = {"imp": imp}
        for cand in (True, False):
            tag = "with" if cand else "without"
            k_s = next(k for k, (arm, r, c) in enumerate(jobs)
                       if arm == "single" and r == si and c is cand)
            g = gt[("single", si)]
            tg = [str(x) for x in (g.get("target_items") or [])]
            rec[f"single_{tag}"] = (ndcg_from(*lane_scores[k_s], tg, 10)
                                    if k_s in lane_scores else 0.0)
            lanes = by_imp_lane.get((imp, cand), {})
            rec[f"n_lanes_{tag}"] = len(lanes)
            for it, k in lanes.items():
                tgi = [str(x) for x in (gt[("perintent", jobs[k][1])].get("target_items") or [])]
                rec[f"lane_{tag}_{it}"] = (ndcg_from(*lane_scores[k], tgi, 10)
                                           if k in lane_scores else 0.0)
            # A1: fuse this impression's active lanes into one list, no label read.
            live_lanes = [lane_scores[k] for k in lanes.values() if k in lane_scores]
            if live_lanes:
                pool = live_lanes[0][0]
                ranked = [(np.argsort(-s).astype(np.int64), np.sort(s)[::-1].astype(np.float32))
                          for p, s in live_lanes if p == pool]
                if ranked:
                    fused = F.fuse(ranked, a.fusion, len(pool))
                    fi = fused[0] if isinstance(fused, tuple) else fused
                    sc = np.zeros(len(pool), dtype=np.float32)
                    sc[np.asarray(fi)] = np.arange(len(fi), 0, -1, dtype=np.float32)
                    rec[f"fused_{tag}"] = ndcg_from(pool, sc, tg, 10)
        rows.append(rec)

    R = pd.DataFrame(rows)
    intents = sorted(multi.intent.unique())
    out = {"label": a.label, "checkpoint": a.checkpoint, "n_impressions": len(R),
           "fusion": a.fusion, "protocol_note": "MACRO = oracle-routed; A1 = label-free fusion"}

    print(f"\n{'':<26}{'有候选':>11}{'无候选':>11}{'Δ':>11}")
    print("-" * 59)
    for tag in ("with", "without"):
        per = {it: R[f"lane_{tag}_{it}"].dropna().mean() for it in intents
               if f"lane_{tag}_{it}" in R}
        out[f"perintent_macro_{tag}"] = float(np.mean(list(per.values())))
        out[f"perintent_per_intent_{tag}"] = {k: float(v) for k, v in per.items()}
        # single credited to each intent the impression actually fired, same mix as above
        sm = []
        for it in intents:
            mask = R[f"lane_{tag}_{it}"].notna() if f"lane_{tag}_{it}" in R else None
            if mask is not None and mask.any():
                sm.append(R.loc[mask, f"single_{tag}"].mean())
        out[f"single_macro_{tag}"] = float(np.mean(sm))
        out[f"fused_{tag}"] = float(R[f"fused_{tag}"].dropna().mean())
        out[f"single_flat_{tag}"] = float(R[f"single_{tag}"].mean())

    def line(name, a_, b_):
        print(f"{name:<26}{a_:>11.4f}{b_:>11.4f}{b_-a_:>+11.4f}")
    print("MACRO (oracle-routed)")
    line("  per-intent", out["perintent_macro_with"], out["perintent_macro_without"])
    line("  single-query", out["single_macro_with"], out["single_macro_without"])
    line("  decomposition margin",
         out["perintent_macro_with"] - out["single_macro_with"],
         out["perintent_macro_without"] - out["single_macro_without"])
    print("A1 (label-free)")
    line("  fused lanes", out["fused_with"], out["fused_without"])
    line("  single-query", out["single_flat_with"], out["single_flat_without"])
    line("  decomposition margin",
         out["fused_with"] - out["single_flat_with"],
         out["fused_without"] - out["single_flat_without"])
    print("\nper-intent breakdown")
    for it in intents:
        w = out["perintent_per_intent_with"].get(it, float("nan"))
        o = out["perintent_per_intent_without"].get(it, float("nan"))
        print(f"{'  ' + it:<26}{w:>11.4f}{o:>11.4f}{o-w:>+11.4f}")

    p = ROOT / f"results/rebuttal/mind_cand_ablation__{a.label}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    R.to_parquet(ROOT / f"results/rebuttal/mind_cand_ablation__{a.label}_rows.parquet", index=False)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
