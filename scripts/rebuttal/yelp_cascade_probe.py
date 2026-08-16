"""Can the locality lane act as a recall stage for the other three?

The flat fusion treats every lane as an equal voter. But `locality` is not a preference the way
`personalized` / `complementary` / `trending` are — it is a *constraint*: the other three say what
kind of place, locality says where it has to be. A constraint should bound the candidate set, not
cast a vote inside it.

Whether that works is decided by one number the per-intent tables never reported: the locality
lane's **recall@K**, not its NDCG@10. As a ranker it is the weakest lane on Yelp (0.0140); as a
filter all that matters is whether the answer is inside its top-K. This measures both that and what
the cascade would actually score, so the design is chosen from the number rather than the story.
"""
from __future__ import annotations
import argparse, glob, json, math, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
LANES = ["personalized", "complementary", "trending", "locality"]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="yl")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-rows", type=int, default=1024)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    a = ap.parse_args()

    import fusion as F
    from yelp_multi_intent_prompt import build_messages
    from category_fusion_eval import context_of, load_rows

    df = load_rows(a.prefix, a.n_rows, 0)
    print(f"{len(df):,} purchases", flush=True)
    jobs, msgs = [], []
    for i in range(len(df)):
        c = context_of(list(df["prompt"].iloc[i])[-1]["content"])
        for it in LANES:
            jobs.append((i, it)); msgs.append(build_messages(intent=it, **c))

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    llm = LLM(model=a.checkpoint, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=4096, enforce_eager=True, seed=0)
    gen = llm.generate([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                        for m in msgs], SamplingParams(temperature=0.0, max_tokens=400))
    texts = [g.outputs[0].text for g in gen]; del llm

    def parse(t):
        m = re.search(r"<answer>(.*?)</answer>", t or "", re.S)
        b = m.group(1) if m else (t or "")
        m2 = re.search(r"\{.*\}", b, re.S)
        if not m2: return ""
        try: q = json.loads(m2.group(0)).get("query", "")
        except Exception:
            m3 = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S); q = m3.group(1) if m3 else ""
        return " ".join(str(q).split())
    queries = [parse(t) for t in texts]

    import torch
    from amazon_qwen_embedding import EmbeddingClient, query_input
    idx = ROOT / f"data/processed/{a.prefix}_qwen3_embedding_4b"
    ids = np.load(idx / "item_ids.npy", allow_pickle=False)
    pos = {str(x): i for i, x in enumerate(ids.tolist())}
    D = torch.from_numpy(np.asarray(np.load(idx / "item_embeddings.npy", mmap_mode="r"))).to(
        "cuda" if torch.cuda.is_available() else "cpu", torch.float32)
    cli = EmbeddingClient()
    live = [i for i, q in enumerate(queries) if q]
    qe = np.concatenate([cli.embed([query_input(queries[i]) for i in live[b:b+128]])
                         for b in range(0, len(live), 128)])
    TOP = 5000
    top: dict[int, tuple] = {}
    for b in range(0, len(live), 64):
        Q = torch.from_numpy(qe[b:b+64]).to(D.device, torch.float32)
        S = Q @ D.T; tk = torch.topk(S, TOP, dim=1)
        for j, i in enumerate(live[b:b+64]):
            top[i] = (tk.indices[j].cpu().numpy().astype(np.int64),
                      tk.values[j].cpu().numpy().astype(np.float32))
        del S, tk

    gts = [json.loads(x["ground_truth"]) for x in df["reward_model"]]
    tix = [pos.get(str(g.get("target_item"))) for g in gts]
    by = {}
    for k, (r, it) in enumerate(jobs):
        by.setdefault(r, {})[it] = k

    def ndcg(rank, kk): return 1.0 / math.log2(rank + 1) if rank and rank <= kk else 0.0

    print("\n=== locality lane 作为召回层:recall@K ===")
    for K in (100, 500, 1000, 2000, 5000):
        hit = []
        for i, ti in enumerate(tix):
            k = by.get(i, {}).get("locality")
            if ti is None or k not in top: continue
            hit.append(bool((top[k][0][:K] == ti).any()))
        print(f"  recall@{K:<5} {np.mean(hit):.1%}   (n={len(hit)})")

    # ---- hard geographic filter, for comparison with the text-expressed one ----
    # The locality lane expresses the constraint in text and recalls 11.2%@1000. A filter computed
    # from lat/long expresses the same constraint exactly. Running both answers whether the
    # constraint itself is useless here or only its text encoding is.
    import math as _m
    m_all = pd.read_parquet(ROOT / f"data/processed/{a.prefix}_item_meta.parquet").set_index("item_id")
    lat_d, lon_d = m_all["latitude"].to_dict(), m_all["longitude"].to_dict()
    ids_s = [str(x) for x in ids.tolist()]
    plat = np.array([lat_d.get(x, np.nan) for x in ids_s], dtype=float)
    plon = np.array([lon_d.get(x, np.nan) for x in ids_s], dtype=float)
    inter = pd.read_parquet(ROOT / f"data/processed/{a.prefix}_interactions.parquet")
    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort")
    hist_c = {}
    for u_, g_ in inter.groupby("user_id", sort=False):
        it_ = g_.item_id.tolist()[:-1]
        hl = [lat_d.get(x) for x in it_ if lat_d.get(x) is not None]
        ho = [lon_d.get(x) for x in it_ if lon_d.get(x) is not None]
        if hl:
            hist_c[u_] = (float(np.median(hl)), float(np.median(ho)))

    print("\n=== 硬地理过滤(经纬度)===")
    print(f"{'半径':>8}{'NDCG@10':>10}{'HR@10':>9}{'NDCG@100':>11}{'目标被过滤掉':>14}")
    for RAD in (10, 20, 50, 100):
        vals, lost = [], 0
        for i, ti in enumerate(tix):
            if ti is None: continue
            ks = {it: by[i][it] for it in LANES if by.get(i, {}).get(it) in top}
            if not ks: continue
            c = hist_c.get(gts[i].get("user_id"))
            if c is None: continue
            cla, clo = c
            k_ = _m.cos(_m.radians(cla))
            dp = np.hypot((plon - clo) * 111.32 * k_, (plat - cla) * 110.57)
            keep = set(np.where(dp <= RAD)[0].tolist())
            if ti not in keep:
                vals.append(0.0); lost += 1; continue
            sub = []
            for k_i in ks.values():
                i_, s_ = top[k_i]
                msk = np.array([x in keep for x in i_])
                if msk.any(): sub.append((i_[msk], s_[msk]))
            if not sub: vals.append(0.0); continue
            fz = F.fuse(sub, "rrf60", 1000)
            h = np.where(np.asarray(fz) == ti)[0]
            vals.append(int(h[0]) + 1 if h.size else 0)
        v = np.array(vals)
        print(f"{RAD:>6}km{np.mean([ndcg(int(x),10) for x in v]):>10.4f}"
              f"{np.mean((v>0)&(v<=10)):>9.4f}{np.mean([ndcg(int(x),100) for x in v]):>11.4f}"
              f"{lost/max(1,len(v)):>14.1%}")

    print("\n=== 级联 vs 扁平融合 ===")
    rows = []
    for i, ti in enumerate(tix):
        if ti is None: continue
        ks = {it: by[i][it] for it in LANES if by.get(i, {}).get(it) in top}
        if "locality" not in ks: continue
        others = [(top[ks[it]][0], top[ks[it]][1]) for it in LANES if it != "locality" and it in ks]
        if not others: continue
        flat = F.fuse([(top[k][0], top[k][1]) for k in ks.values()], "rrf60", 1000)
        fr = np.where(np.asarray(flat) == ti)[0]
        r_flat = int(fr[0]) + 1 if fr.size else 0
        row = {"r_flat": r_flat}
        for K in (500, 1000, 2000, 5000):
            cand = set(top[ks["locality"]][0][:K].tolist())
            sub = [(np.array([x for x in i_ if x in cand], dtype=np.int64),
                    np.array([s for x, s in zip(i_, s_) if x in cand], dtype=np.float32))
                   for i_, s_ in others]
            sub = [(x, y) for x, y in sub if len(x)]
            if not sub: row[f"r_c{K}"] = 0; continue
            cf = F.fuse(sub, "rrf60", 1000)
            h = np.where(np.asarray(cf) == ti)[0]
            row[f"r_c{K}"] = int(h[0]) + 1 if h.size else 0
        rows.append(row)
    R = pd.DataFrame(rows)
    print(f"{'方案':<22}{'NDCG@10':>10}{'HR@10':>9}{'NDCG@100':>11}")
    print(f"{'扁平融合(4 lane)':<22}{np.mean([ndcg(r,10) for r in R.r_flat]):>10.4f}"
          f"{np.mean((R.r_flat>0)&(R.r_flat<=10)):>9.4f}{np.mean([ndcg(r,100) for r in R.r_flat]):>11.4f}")
    for K in (500, 1000, 2000, 5000):
        c = R[f"r_c{K}"]
        print(f"{'级联 locality@'+str(K):<22}{np.mean([ndcg(r,10) for r in c]):>10.4f}"
              f"{np.mean((c>0)&(c<=10)):>9.4f}{np.mean([ndcg(r,100) for r in c]):>11.4f}")
    R.to_parquet(ROOT / f"results/rebuttal/cascade_{a.prefix}__{a.label}.parquet", index=False)
    print(f"\nwrote results/rebuttal/cascade_{a.prefix}__{a.label}.parquet")


if __name__ == "__main__":
    main()
