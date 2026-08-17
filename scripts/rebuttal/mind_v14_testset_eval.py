"""v7 vs v14 on the MIND test set, published protocol (oracle-routed MACRO NDCG@10).

Eight arms: {v7 prompts, v14 prompts} x {per-intent, multi-intent single} x {base, trained}. That
gives the decomposition margin twice for each version — zero-shot and after training — which is the
quantity the ablation is about. GENERALISATION.md 3.7 measured it on the base model only and said a
trained replication was needed; this is that replication.

Two things are held fixed so the versions are comparable:

* the same impressions. v14's rows were built from v7's own parquet, so impression ids line up and
  the sample is drawn from the intersection. Scores are paired per impression.
* the same single-query arm. v7's only completed single-query MIND run uses the multi-intent-aware
  prompt (`mind_single_query_multi_400step`; the plain-prompt run stopped at step 20), so v14's
  single arm uses it too. The plain prompt is the weaker of the two and would have inflated v14's
  margin in the direction being tested.

Retrieval ranks inside each impression's own candidate pool from `ground_truth`, unchanged between
versions — only the prompt differs.
"""
from __future__ import annotations

import argparse
import collections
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
BASE = "Qwen/Qwen3-4B-Instruct-2507"
CK = ROOT / "checkpoints"

ARMS = [
    # label,            dataset dir,                        checkpoint
    ("v7  per-intent  base",    "mind_candidate_aware_intent_next1_v7",  BASE),
    ("v7  per-intent  trained", "mind_candidate_aware_intent_next1_v7",
     str(CK / "mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf")),
    ("v14 per-intent  base",    "mind_v14_nocand_intent",                BASE),
    ("v14 per-intent  trained", "mind_v14_nocand_intent",
     str(CK / "mind_v14_nocand_intent_400step/global_step_400/actor/merged_hf")),
    ("v7  single(mi)  base",    "__v7_singlemulti__",                    BASE),
    ("v7  single(mi)  trained", "__v7_singlemulti__",
     str(CK / "mind_single_query_multi_400step/global_step_400/actor/merged_hf")),
    ("v14 single(mi)  base",    "mind_v14_nocand_singlemulti",           BASE),
    ("v14 single(mi)  trained", "mind_v14_nocand_singlemulti",
     str(CK / "mind_v14_nocand_singlemulti_400step/global_step_400/actor/merged_hf")),
]


def ndcg(ranks, k=10) -> float:
    r = np.sort(np.asarray(ranks))
    h = r[r <= k]
    if h.size == 0:
        return 0.0
    ideal = sum(1.0 / math.log2(i + 2.0) for i in range(min(len(r), k)))
    return float(np.sum(1.0 / np.log2(h + 1.0))) / ideal if ideal else 0.0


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
    if name == "__v7_singlemulti__":
        # v7's single arm has no dedicated dataset: it is the v7 context rendered through the
        # multi-intent single template. Built here the same way build_mind_v14_nocand.py does it,
        # so the v7 and v14 single arms differ only by the candidate block.
        sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
        import mind_candidate_aware_intent_prompt as P
        from build_mind_v14_nocand import V2_RE
        v7, sq = load("mind_candidate_aware_intent_next1_v7"), load("mind_single_query_next1")
        ctxs = {}
        for imp, p in zip(v7["imp"], v7["prompt"]):
            if imp in ctxs:
                continue
            m = V2_RE.match([dict(x) for x in p][-1]["content"])
            ctxs[imp] = m.groupdict()
        df = sq[sq["imp"].isin(ctxs)].drop_duplicates("imp").reset_index(drop=True)
        df["prompt"] = [
            [{"role": "system", "content": P.SINGLE_MULTI_SYSTEM_PROMPT},
             {"role": "user", "content": P.USER_TEMPLATE_V2.format(
                 intent_label="Next-click (weigh all intents)",
                 intent_objective=P.SINGLE_MULTI_OBJECTIVE,
                 **{k: ctxs[i][k] for k in ("long_term_history", "current_session",
                                            "trending_context", "zeitgeist_context",
                                            "candidate_news")})}]
            for i in df["imp"]]
        return df
    fs = sorted(glob.glob(str(ROOT / f"data/processed/{name}/test-*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df["imp"] = df["extra_info"].apply(lambda e: str(e["impression_id"]))
    df["gold"] = df["extra_info"].apply(lambda e: e.get("intent"))
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-intent-rows", type=int, default=512, help="per gold intent")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    ap.add_argument("--out", default="results/rebuttal/MIND_V14_TESTSET.md")
    a = ap.parse_args()

    sets = {name: load(name) for name in {d for _, d, _ in ARMS}}
    shared = set.intersection(*[set(df["imp"]) for df in sets.values()])
    print(f"{len(shared):,} impressions present in every arm", flush=True)

    # Sample per gold intent from the per-intent set, then carry those impressions everywhere.
    pi = sets["mind_v14_nocand_intent"]
    pi = pi[pi["imp"].isin(shared)]
    rng = np.random.RandomState(a.seed)
    keep = []
    for g, grp in pi.groupby("gold", sort=True):
        idx = np.sort(rng.permutation(len(grp))[:a.per_intent_rows])
        keep.append(grp.iloc[idx])
    sample = pd.concat(keep, ignore_index=True)
    imps = set(sample["imp"])
    print(f"sample: {len(sample):,} rows / {len(imps):,} impressions | "
          f"{sample.gold.value_counts().to_dict()}", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    import torch
    from mind_qwen_embedding import EmbeddingClient, query_input
    idx = ROOT / "data/processed/mind_qwen3_embedding_4b"
    ids = [str(x) for x in np.load(idx / "news_ids.npy", allow_pickle=True).tolist()]
    pos = {x: i for i, x in enumerate(ids)}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Dt = torch.from_numpy(np.asarray(np.load(idx / "news_embeddings.npy", mmap_mode="r"),
                                     dtype=np.float32)).to(dev)
    cli = EmbeddingClient()

    results = {}
    for label, dset, ckpt in ARMS:
        if not (ckpt == BASE or Path(ckpt).exists()):
            print(f"SKIP {label}: {ckpt} missing", flush=True)
            continue
        df = sets[dset]
        rows = (sample[["imp", "gold"]].merge(df, on="imp", suffixes=("", "_y"))
                if "per-intent" in label else
                df[df["imp"].isin(imps)].drop_duplicates("imp").reset_index(drop=True))
        if "per-intent" in label:
            rows = rows[rows["gold"] == rows["gold_y"]] if "gold_y" in rows else rows
        tok = AutoTokenizer.from_pretrained(ckpt)
        llm = LLM(model=ckpt, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
                  max_model_len=16384, enforce_eager=True, seed=0)
        gen = llm.generate(
            [tok.apply_chat_template([dict(m) for m in p], tokenize=False, add_generation_prompt=True)
             for p in rows["prompt"]], SamplingParams(temperature=0.0, max_tokens=400))
        del llm
        torch.cuda.empty_cache()
        qs = [parse(g.outputs[0].text) for g in gen]
        live = [i for i, q in enumerate(qs) if q]
        qe = np.concatenate([cli.embed([query_input(qs[i]) for i in live[b:b + 128]])
                             for b in range(0, len(live), 128)])
        per = collections.defaultdict(list)
        for b in range(0, len(live), 128):
            Q = torch.from_numpy(qe[b:b + 128]).to(dev, torch.float32)
            S = Q @ Dt.T
            for j, i in enumerate(live[b:b + 128]):
                gt = json.loads(rows["reward_model"].iloc[i]["ground_truth"])
                pool = [str(x) for x in (gt.get("candidate_items") or []) if str(x) in pos]
                tg = [str(x) for x in (gt.get("target_items") or []) if str(x) in set(pool)]
                if not pool or not tg:
                    continue
                sc = S[j][torch.tensor([pos[x] for x in pool], device=dev)]
                o = {x: k for k, x in enumerate(pool)}
                rk = [1 + int((sc > sc[o[t]]).sum().item()) for t in tg]
                per[str(rows["gold"].iloc[i]) if "per-intent" in label
                    else str(sample.set_index("imp")["gold"].get(rows["imp"].iloc[i], "single"))
                    ].append(ndcg(rk))
            del S
        macro = float(np.mean([np.mean(v) for v in per.values()]))
        results[label] = {"macro_ndcg10": macro, "n": sum(len(v) for v in per.values()),
                          "parse": float(len(live) / max(1, len(qs))),
                          "per_intent": {k: float(np.mean(v)) for k, v in sorted(per.items())}}
        print(f"{label:<26} {macro:.4f}  n={results[label]['n']:,} parse={results[label]['parse']:.3f}",
              flush=True)

    out = ROOT / a.out
    L = ["# MIND v7 vs v14 — test set, oracle-routed MACRO NDCG@10", "",
         f"Sample: {a.per_intent_rows} impressions per gold intent, shared across all arms "
         f"(seed {a.seed}). Retrieval inside each impression's own pool.", "",
         "| arm | MACRO N@10 | n | parse |", "|---|---|---|---|"]
    for k, v in results.items():
        L.append(f"| {k} | {v['macro_ndcg10']:.4f} | {v['n']:,} | {v['parse']:.3f} |")
    L += ["", "## 分解边际 (per-intent − single)", "",
          "| | base | trained |", "|---|---|---|"]
    for ver in ("v7 ", "v14"):
        row = []
        for st in ("base", "trained"):
            p = results.get(f"{ver} per-intent  {st}"); s = results.get(f"{ver} single(mi)  {st}")
            row.append(f"{p['macro_ndcg10'] - s['macro_ndcg10']:+.4f}" if p and s else "—")
        L.append(f"| {ver.strip()} | {row[0]} | {row[1]} |")
    out.write_text("\n".join(L) + "\n")
    (out.with_suffix(".json")).write_text(json.dumps(results, indent=2) + "\n")
    print("\n".join(L[-8:]))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
