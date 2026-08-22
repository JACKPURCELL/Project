"""Exact full-catalogue rank of the target: their generations against ours, in one pipeline.

Cutoff metrics answer "is it in the head"; rank answers "how far off is it when it is not", which is the
quantity our mechanism claims to move. This scores GLoSS's released generations and our lanes with the
same frozen retriever over the same 12,094-item 2014 catalogue and the same held-out targets, so the
retriever, the index and the ground truth are not variables.

Fusion is computed over the whole catalogue rather than a top-1000 dump: z-normalise each list's scores
over all items, take the per-item max, rank. That removes the censoring that made mean and median rank
uncomputable before (78% of rows fell outside the truncated dumps), and it also removes the truncated-
prefix distortion in zmax, where a flat lane's small standard deviation inflates its top item.

Arms: their 5 beams fused, their best single beam, our 4 lanes fused, our best single lane, our single-
query arm, and Last Item Search. Reported as median, mean, MRR and the share inside each cutoff.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys

import numpy as np
import pandas as pd

sys.path[:0] = ["/home/ubuntu/Project/src", "/home/ubuntu/Project/scripts/rebuttal"]
ROOT = "/home/ubuntu/Project"
INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]


def parse(t):
    m = re.search(r"<answer>(.*?)</answer>", t or "", re.S)
    b = m.group(1) if m else (t or "")
    m2 = re.search(r"\{.*\}", b, re.S)
    if not m2:
        return ""
    try:
        return " ".join(str(json.loads(m2.group(0)).get("query", "")).split())
    except Exception:  # noqa: BLE001
        m3 = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S)
        return " ".join((m3.group(1) if m3 else "").split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="b14")
    ap.add_argument("--index-prefix", default="b14")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gen-file", default="data/gloss/beauty_llama8b_test.json")
    ap.add_argument("--n-rows", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.30)
    ap.add_argument("--label", default="b14_vs_gloss")
    a = ap.parse_args()

    from category_fusion_eval import context_of, load_rows
    from amazon_multi_intent_prompt import build_messages
    import amazon_multi_intent_prompt as DESC
    from amazon_qwen_embedding import EmbeddingClient, query_input

    df = load_rows(a.prefix, a.n_rows, 0)
    gts = [json.loads(x["ground_truth"]) for x in df["reward_model"]]
    users = [str(e["user_id"]) for e in df["extra_info"]]
    gloss = {str(g["reviewer_id"]): g for g in json.load(open(f"{ROOT}/{a.gen_file}"))}
    keep = [i for i in range(len(df)) if users[i] in gloss]
    print(f"{len(df):,} rows | {len(keep):,} shared with their file", flush=True)

    meta = pd.read_parquet(f"{ROOT}/data/processed/{a.prefix}_item_meta.parquet").set_index("item_id")
    title = meta["title"].astype(str).to_dict()
    inter = pd.read_parquet(f"{ROOT}/data/processed/{a.prefix}_interactions.parquet")
    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort")
    hist = inter.groupby("user_id")["item_id"].apply(lambda s: [str(x) for x in s]).to_dict()

    ctxs = [context_of(list(df["prompt"].iloc[i])[-1]["content"]) for i in keep]
    msgs = [build_messages(intent=it, **c) for c in ctxs for it in INTENTS]
    single = [DESC.build_single_messages(**c) if hasattr(DESC, "build_single_messages") else None
              for c in ctxs]
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    llm = LLM(model=a.checkpoint, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=4096, enforce_eager=True, seed=0)
    gen = llm.generate([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                        for m in msgs], SamplingParams(temperature=0.0, max_tokens=400))
    del llm
    ours = [parse(g.outputs[0].text) for g in gen]
    print(f"our parse {np.mean([bool(q) for q in ours]):.3f}", flush=True)

    idx = f"{ROOT}/data/processed/{a.index_prefix}_qwen3_embedding_4b"
    ids = np.load(f"{idx}/item_ids.npy", allow_pickle=False).tolist()
    pos = {str(x): j for j, x in enumerate(ids)}
    E = np.asarray(np.load(f"{idx}/item_embeddings.npy", mmap_mode="r"), dtype=np.float32)
    N = E.shape[0]
    cli = EmbeddingClient()

    def embed(texts):
        out = []
        for b in range(0, len(texts), 128):
            out.append(np.asarray(cli.embed([query_input(t) for t in texts[b:b + 128]]),
                                  dtype=np.float32))
        return np.concatenate(out) if out else np.zeros((0, E.shape[1]), np.float32)

    strip = lambda q: re.sub(r"^Title:\s*", "", html.unescape(str(q or "")).strip(), flags=re.I)
    their_q = [[strip(q) for q in gloss[users[i]]["generated_sequences"]] for i in keep]
    lis_q = []
    for i in keep:
        h = [x for x in hist.get(users[i], []) if x != str(gts[i].get("target_item"))]
        lis_q.append(title.get(h[-1], "") if h else "")

    flat = [q for v in their_q for q in v] + ours + lis_q
    V = embed(flat)
    n_their = sum(len(v) for v in their_q)
    Vt, Vo, Vl = V[:n_their], V[n_their:n_their + len(ours)], V[n_their + len(ours):]

    def full_rank(vecs, ti):
        """z-normalise each list over the whole catalogue, take the per-item max, rank the target."""
        if len(vecs) == 0:
            return N
        Z = E @ np.asarray(vecs).T                      # N x k
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
        s = Z.max(1)
        return 1 + int(np.count_nonzero(s > s[ti]))

    rows = []
    off = 0
    for j, i in enumerate(keep):
        ti = pos.get(str(gts[i].get("target_item")))
        if ti is None:
            off += len(their_q[j])
            continue
        tv = Vt[off:off + len(their_q[j])]
        off += len(their_q[j])
        ov = Vo[j * 4:(j + 1) * 4]
        ov = np.asarray([v for k, v in enumerate(ov) if ours[j * 4 + k]])
        r = {"key": df["key"].iloc[i]}
        r["their_fused"] = full_rank(tv, ti)
        r["their_best"] = min(full_rank(v[None, :], ti) for v in tv) if len(tv) else N
        r["our_fused"] = full_rank(ov, ti) if len(ov) else N
        r["our_best"] = min(full_rank(v[None, :], ti) for v in ov) if len(ov) else N
        r["lis"] = full_rank(Vl[j][None, :], ti) if lis_q[j] else N
        rows.append(r)
        if (j + 1) % 512 == 0:
            print(f"  scored {j+1}/{len(keep)}", flush=True)
    R = pd.DataFrame(rows)
    R.to_parquet(f"{ROOT}/results/rebuttal/rank_vs_gloss__{a.label}.parquet", index=False)

    print(f"\nn={len(R)}  目录 {N:,}（全库精确名次，无截断）")
    print(f"{'arm':30s} {'中位':>8} {'均值':>9} {'MRR':>8} {'<=5':>7} {'<=10':>7} {'<=100':>7} {'<=1000':>8}")
    for nm, c in (("他们 5 beam 融合", "their_fused"), ("他们最好的单条 beam", "their_best"),
                  ("我们 4 lane 融合", "our_fused"), ("我们最好的单条 lane", "our_best"),
                  ("LIS", "lis")):
        v = R[c].values
        print(f"{nm:30s} {np.median(v):8.0f} {v.mean():9.1f} {np.mean(1/v):8.4f} "
              f"{np.mean(v<=5):7.4f} {np.mean(v<=10):7.4f} {np.mean(v<=100):7.4f} {np.mean(v<=1000):8.4f}")


if __name__ == "__main__":
    main()
