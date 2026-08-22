"""How to spend K slots across m lanes: per-lane quota against one fused list, at matched K.

Their published Recall@5 is a slate of 5 independent retrievals (5 beams, top-1 each), ours is the
top-5 of one fused list, and we measured that our 4 lanes collapse onto 2.65 distinct items. This
asks the design question directly: if every lane contributes its top-`--per-lane` items instead, how
much of the catalogue do K slots actually cover?

Every arm is scored at the K it actually returns, so nothing is compared across different slate
sizes. Already-purchased items are masked before ranking (the held-out target repeats a purchase for
0.00% of these rows, so a seen item in a slot is a wasted slot), and the unmasked numbers are printed
next to it so the cost of that choice is visible.
"""
from __future__ import annotations

import argparse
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
INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]


def ndcg(rank: int, k: int) -> float:
    return 1.0 / math.log2(rank + 1) if rank and rank <= k else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--index-prefix", default=None)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-rows", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--with-lis", action="store_true",
                    help="add Last Item Search as one more lane: its query is the last purchased "
                         "item's own title, so it needs no generation and no training. It covers the "
                         "one direction none of the four intents do, since complementary is defined "
                         "to leave the last purchase's category. Decides whether the intent set is "
                         "worth changing before any SFT data is built.")
    a = ap.parse_args()
    ipfx = a.index_prefix or a.prefix

    from category_fusion_eval import context_of, load_rows
    from amazon_multi_intent_prompt import build_messages
    df = load_rows(a.prefix, a.n_rows, a.seed)
    print(f"{len(df):,} rows", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    msgs, owner = [], []
    for i in range(len(df)):
        c = context_of(list(df["prompt"].iloc[i])[-1]["content"])
        for it in INTENTS:
            msgs.append(build_messages(intent=it, **c))
            owner.append(i)
    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    llm = LLM(model=a.checkpoint, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=4096, enforce_eager=True, seed=a.seed)
    gen = llm.generate([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                        for m in msgs], SamplingParams(temperature=0.0, max_tokens=a.max_tokens))
    del llm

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

    lanes_q: dict[int, list[str]] = {}
    for i, g in zip(owner, gen):
        lanes_q.setdefault(i, []).append(parse(g.outputs[0].text))
    print(f"parse {np.mean([bool(q) for v in lanes_q.values() for q in v]):.3f}", flush=True)

    if a.with_lis:
        base_ = a.prefix.replace("_all", "")
        _m = pd.read_parquet(ROOT / f"data/processed/{base_}_item_meta.parquet").set_index("item_id")
        _t = _m["title"].astype(str).to_dict()
        _in = pd.read_parquet(ROOT / f"data/processed/{base_}_interactions.parquet")
        _in = _in.sort_values(["user_id", "timestamp"], kind="mergesort")
        _h = _in.groupby("user_id")["item_id"].apply(list).to_dict()
        n_lis = 0
        for i in range(len(df)):
            u = str(df["extra_info"].iloc[i]["user_id"])
            t = str(json.loads(df["reward_model"].iloc[i]["ground_truth"]).get("target_item"))
            h = [str(x) for x in _h.get(u, []) if str(x) != t]
            q = _t.get(h[-1], "") if h else ""
            lanes_q.setdefault(i, []).append(q)
            n_lis += bool(q)
        print(f"LIS lane added for {n_lis:,}/{len(df):,} rows", flush=True)

    idx = ROOT / f"data/processed/{ipfx}_qwen3_embedding_4b"
    ids = np.load(idx / "item_ids.npy", allow_pickle=False).tolist()
    pos = {str(x): j for j, x in enumerate(ids)}
    D = np.asarray(np.load(idx / "item_embeddings.npy", mmap_mode="r"), dtype=np.float32)
    inter = pd.read_parquet(ROOT / f"data/processed/{a.prefix.replace('_all','')}_interactions.parquet")
    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort")
    hist = inter.groupby("user_id")["item_id"].apply(list).to_dict()

    from amazon_qwen_embedding import EmbeddingClient, query_input
    import fusion as F
    cli = EmbeddingClient()
    flat = [(i, q) for i in range(len(df)) for q in lanes_q.get(i, []) if q]
    qe = np.concatenate([cli.embed([query_input(q) for _, q in flat[b:b + 128]])
                         for b in range(0, len(flat), 128)]).astype(np.float32)

    gts = [json.loads(x["ground_truth"]) for x in df["reward_model"]]
    tgt = [pos.get(str(g.get("target_item"))) for g in gts]
    users = [str(e["user_id"]) for e in df["extra_info"]]
    seen = [{pos[str(x)] for x in hist.get(u, []) if str(x) in pos and pos[str(x)] != t}
            for u, t in zip(users, tgt)]

    out: dict[str, list[int]] = {}
    for mask in (False, True):
        per_user: dict[int, list] = {}
        for b in range(0, len(flat), 128):
            S = qe[b:b + 128] @ D.T
            for j in range(S.shape[0]):
                i = flat[b + j][0]
                s = S[j].copy()
                if mask:
                    s[list(seen[i])] = -1e9
                part = np.argpartition(-s, 1000)[:1000]
                o = part[np.argsort(-s[part])]
                per_user.setdefault(i, []).append((o, s[o]))
        tag = "mask" if mask else "raw "
        def rr_advance(L, k):
            """Round-robin with skip-and-advance: when the lane's next candidate is already in the
            slate, that lane moves on to its own following candidate inside the same round. Every
            lane therefore contributes a distinct item per round, and K slots always hold K distinct
            items. `interleave` in fusion.py skips the collision but does not advance, so a lane that
            collides contributes nothing that round; with 2.63 distinct top-1s across 4 lanes that
            happens often enough to matter."""
            ptr = [0] * len(L)
            out: list[int] = []
            while len(out) < k:
                moved = False
                for j, (o, _) in enumerate(L):
                    while ptr[j] < len(o) and int(o[ptr[j]]) in out:
                        ptr[j] += 1
                    if ptr[j] < len(o):
                        out.append(int(o[ptr[j]]))
                        ptr[j] += 1
                        moved = True
                        if len(out) >= k:
                            break
                if not moved:
                    break
            return out

        rank_rows = []
        for i in range(len(df)):
            if tgt[i] is None or i not in per_user:
                continue
            L = per_user[i]
            r = {"i": i}
            for k in (1, 2):                     # per-lane quota, dedup, ordered by own score
                d: dict[int, float] = {}
                for o, s in L:
                    for x, v in zip(o[:k].tolist(), s[:k].tolist()):
                        d[int(x)] = max(d.get(int(x), -1e9), float(v))
                sl = [x for x, _ in sorted(d.items(), key=lambda kv: -kv[1])]
                r[f"quota{k}_rank"] = sl.index(tgt[i]) + 1 if tgt[i] in sl else 0
                r[f"quota{k}_size"] = len(sl)
            for how, key in (("zmax", "fused"), ("interleave", "inter")):
                f = F.fuse([(o, s) for o, s in L], how, 1000)
                f = np.asarray(f[0] if isinstance(f, tuple) else f)
                hit = np.where(f == tgt[i])[0]
                r[f"{key}_rank"] = int(hit[0]) + 1 if hit.size else 0
            for k in (4, 5, 8):
                sl = rr_advance(L, k)
                r[f"rr{k}_rank"] = sl.index(tgt[i]) + 1 if tgt[i] in sl else 0
                r[f"rr{k}_size"] = len(sl)
            rank_rows.append(r)
        R = pd.DataFrame(rank_rows)
        print(f"\n--- {tag} (n={len(R)})")
        print(f"  每 lane 取 1，{R['quota1_size'].mean():.2f} 个不同商品: "
              f"R@4 {np.mean([bool(x) and x<=4 for x in R['quota1_rank']]):.4f} "
              f"N@4 {np.mean([ndcg(x,4) for x in R['quota1_rank']]):.4f}")
        print(f"  每 lane 取 2，{R['quota2_size'].mean():.2f} 个不同商品: "
              f"R@8 {np.mean([bool(x) and x<=8 for x in R['quota2_rank']]):.4f} "
              f"N@8 {np.mean([ndcg(x,8) for x in R['quota2_rank']]):.4f}")
        for k in (4, 5, 8):
            print(f"  融合 zmax  top-{k}: R@{k} {np.mean([bool(x) and x<=k for x in R['fused_rank']]):.4f} "
                  f"N@{k} {np.mean([ndcg(x,k) for x in R['fused_rank']]):.4f}")
        for k in (4, 5, 8):
            print(f"  interleave top-{k}: R@{k} {np.mean([bool(x) and x<=k for x in R['inter_rank']]):.4f} "
                  f"N@{k} {np.mean([ndcg(x,k) for x in R['inter_rank']]):.4f}")
        for k in (4, 5, 8):
            print(f"  rr_advance top-{k}: R@{k} {np.mean([bool(x) and x<=k for x in R[f'rr{k}_rank']]):.4f} "
                  f"N@{k} {np.mean([ndcg(x,k) for x in R[f'rr{k}_rank']]):.4f} "
                  f"(不同商品 {R[f'rr{k}_size'].mean():.2f}/{k})")
        R.to_parquet(ROOT / f"results/rebuttal/slate_budget__{a.label}_{tag.strip()}.parquet", index=False)


if __name__ == "__main__":
    main()
