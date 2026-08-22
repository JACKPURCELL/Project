"""Does fusing the lanes add reachability or inject noise? Compare the fused list against the lanes.

Two readings of "the lanes end up the same" make different predictions, so they can be separated:

  dilution   a single embedding cannot serve several needs; fusion is where that is avoided, and if the
             lanes were identical the fusion would be a no-op, never worse than one lane
  noise      the lanes are near-identical rather than identical, so fusion merges four noisy variants of
             one query and the max-z rule promotes whatever a single lane happened to rank high, pushing
             the target down

Reported per row: each lane's own rank, the best lane's rank (an oracle upper bound on lane selection),
the fused rank, and the pairwise top-10 overlap between lanes. If fused sits below best-lane and the
overlap is high, the merge is injecting noise; if fused sits above the mean lane and the overlap is low,
it is buying coverage.
"""
from __future__ import annotations

import argparse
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
    ap.add_argument("--index-prefix", default=None)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-rows", type=int, default=2048)
    ap.add_argument("--label", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    a = ap.parse_args()
    ipfx = a.index_prefix or a.prefix

    from category_fusion_eval import context_of, load_rows
    from amazon_multi_intent_prompt import build_messages
    import fusion as F
    from amazon_qwen_embedding import EmbeddingClient, query_input

    df = load_rows(a.prefix, a.n_rows, 0)
    ctxs = [context_of(list(df["prompt"].iloc[i])[-1]["content"]) for i in range(len(df))]
    msgs = [build_messages(intent=it, **c) for c in ctxs for it in INTENTS]
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    llm = LLM(model=a.checkpoint, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=4096, enforce_eager=True, seed=0)
    gen = llm.generate([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                        for m in msgs], SamplingParams(temperature=0.0, max_tokens=400))
    del llm
    qs = [parse(g.outputs[0].text) for g in gen]

    idx = f"{ROOT}/data/processed/{ipfx}_qwen3_embedding_4b"
    ids = np.load(f"{idx}/item_ids.npy", allow_pickle=False).tolist()
    pos = {str(x): j for j, x in enumerate(ids)}
    D = np.asarray(np.load(f"{idx}/item_embeddings.npy", mmap_mode="r"), dtype=np.float32)
    cli = EmbeddingClient()
    live = [i for i, q in enumerate(qs) if q]
    Q = np.concatenate([cli.embed([query_input(qs[i]) for i in live[b:b + 128]])
                        for b in range(0, len(live), 128)]).astype(np.float32)
    L = {}
    for j, i in enumerate(live):
        s = D @ Q[j]
        part = np.argpartition(-s, 1000)[:1000]
        o = part[np.argsort(-s[part])]
        L[i] = (o.astype(np.int64), s[o].astype(np.float32))

    gts = [json.loads(x["ground_truth"]) for x in df["reward_model"]]
    rows = []
    for i in range(len(df)):
        ti = pos.get(str(gts[i].get("target_item")))
        if ti is None:
            continue
        lanes = [L[i * 4 + k] for k in range(4) if (i * 4 + k) in L]
        if not lanes:
            continue
        r = {"key": df["key"].iloc[i]}
        lr = []
        for k, (o, s) in enumerate(lanes):
            h = np.where(o == ti)[0]
            rk = int(h[0]) + 1 if h.size else 0
            r[f"lane{k}"] = rk
            lr.append(rk if rk else 10 ** 9)
        r["best_lane"] = min(lr) if min(lr) < 10 ** 9 else 0
        f = F.fuse([(o, s) for o, s in lanes], "zmax", 1000)
        f = np.asarray(f[0] if isinstance(f, tuple) else f)
        h = np.where(f == ti)[0]
        r["fused"] = int(h[0]) + 1 if h.size else 0
        tops = [set(o[:10].tolist()) for o, _ in lanes]
        js = [len(tops[x] & tops[y]) / len(tops[x] | tops[y])
              for x in range(len(tops)) for y in range(x + 1, len(tops))]
        r["top10_jaccard"] = float(np.mean(js)) if js else 0.0
        r["distinct_top1"] = len({int(o[0]) for o, _ in lanes})
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_parquet(f"{ROOT}/results/rebuttal/lane_vs_fusion__{a.label}.parquet", index=False)

    def m(col, k, nd=False):
        v = R[col]
        return (float(np.mean([1 / math.log2(x + 1) if x and x <= k else 0. for x in v])) if nd
                else float(np.mean([bool(x) and x <= k for x in v])))
    print(f"\nn={len(R)}  平均 top-10 两两 Jaccard {R['top10_jaccard'].mean():.3f}  "
          f"四条 lane 不同 top-1 数 {R['distinct_top1'].mean():.2f}")
    print(f"{'arm':26s} {'R@5':>8} {'N@5':>8} {'R@10':>8} {'R@100':>8}")
    for k in range(4):
        print(f"{'lane '+INTENTS[k]:26s} {m(f'lane{k}',5):8.4f} {m(f'lane{k}',5,True):8.4f} "
              f"{m(f'lane{k}',10):8.4f} {m(f'lane{k}',100):8.4f}")
    for nm, c in (("best lane (oracle 上界)", "best_lane"), ("fused (zmax)", "fused")):
        print(f"{nm:26s} {m(c,5):8.4f} {m(c,5,True):8.4f} {m(c,10):8.4f} {m(c,100):8.4f}")
    worse = int(((R["fused"] == 0) & (R["best_lane"] > 0)).sum()
                + ((R["fused"] > 0) & (R["best_lane"] > 0) & (R["fused"] > R["best_lane"])).sum())
    better = int(((R["fused"] > 0) & ((R["best_lane"] == 0) | (R["fused"] < R["best_lane"]))).sum())
    print(f"\n融合比最好的 lane 更差的行 {worse} | 更好的行 {better}  （zmax 取最大 z，理论上可以更差）")


if __name__ == "__main__":
    main()
