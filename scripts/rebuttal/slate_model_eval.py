"""Evaluate a slate-trained policy against the descriptive pipeline on the same rows.

The slate policy answers once per shopper with m named guesses, so `category_fusion_eval.py` cannot
score it - that script generates one query per intent lane. This one builds the slate prompt, parses
the m guesses with the same parser the reward uses, retrieves each, fuses with score-normalised max,
and reports the target's rank in the fused list. Same rows (`load_rows`, seed 0), same index, same
fusion strategy as the tables, so the number sits next to the descriptive pipeline's directly.

`distinct_guesses` and `copied_seen` are counts out of m guesses, not rates - the same convention the
training diagnostics use. They are what say whether the slate reward held the lanes apart.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
TOP = 1000


def stats(ranks, ks=(5, 10, 100)):
    r = [x if x else 10 ** 9 for x in ranks]
    o = {}
    for k in ks:
        o[f"R@{k}"] = sum(x <= k for x in r) / len(r)
        o[f"N@{k}"] = sum(1 / math.log2(x + 1) if x <= k else 0.0 for x in r) / len(r)
    o["MRR"] = sum(1.0 / x for x in r) / len(r)
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="b14")
    ap.add_argument("--index-prefix", default=None)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-rows", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.30)
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()

    from category_fusion_eval import context_of, load_rows
    import slate_lane_prompt as SP
    from compute_slate_reward import parse_slate, _norm
    import fusion as F

    df = load_rows(a.prefix, a.n_rows, a.seed)
    msgs = [SP.build_messages(**context_of(list(df["prompt"].iloc[i])[-1]["content"]))
            for i in range(len(df))]
    print(f"{len(df):,} shoppers", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    llm = LLM(model=a.checkpoint, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=4096, enforce_eager=True, seed=a.seed)
    gen = llm.generate([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                        for m in msgs],
                       SamplingParams(temperature=0.0, max_tokens=a.max_tokens))
    parsed = [parse_slate(g.outputs[0].text) for g in gen]
    del llm

    import torch
    torch.cuda.empty_cache()

    flat, owner = [], []
    for i, p in enumerate(parsed):
        for v in p["guesses"].values():
            flat.append(v)
            owner.append(i)
    print(f"parse {np.mean([p['valid'] for p in parsed]):.3f} | "
          f"format {np.mean([p['format_reward'] for p in parsed]):.3f} | "
          f"{len(flat):,} guesses", flush=True)

    from amazon_qwen_embedding import EmbeddingClient, query_input
    cli = EmbeddingClient()
    vecs = []
    for s in range(0, len(flat), 128):
        vecs.append(np.asarray(cli.embed([query_input(t) for t in flat[s:s + 128]]),
                               dtype=np.float32))
    Q = np.concatenate(vecs) if vecs else np.zeros((0, 2560), dtype=np.float32)

    idx = ROOT / f"data/processed/{a.index_prefix or a.prefix}_qwen3_embedding_4b"
    ids = np.load(idx / "item_ids.npy", allow_pickle=False)
    pos = {str(x): i for i, x in enumerate(ids.tolist())}
    E = np.load(idx / "item_embeddings.npy").astype(np.float32)

    lists: dict[int, list] = {}
    for j in range(len(flat)):
        s = E @ Q[j]
        part = np.argpartition(-s, TOP)[:TOP]
        o = part[np.argsort(-s[part])]
        lists.setdefault(owner[j], []).append((o.astype(np.int64), s[o].astype(np.float32)))

    gts = [json.loads(df["reward_model"].iloc[i]["ground_truth"]) for i in range(len(df))]
    hist = {}
    inter = pd.read_parquet(ROOT / f"data/processed/{a.prefix}_interactions.parquet")
    meta = pd.read_parquet(ROOT / f"data/processed/{a.prefix}_item_meta.parquet").set_index("item_id")
    title = meta["title"].astype(str).to_dict()
    for u, g in inter.groupby("user_id"):
        hist[str(u)] = {_norm(title.get(str(x), "")) for x in g["item_id"]}

    rows = []
    for i in range(len(df)):
        ti = pos.get(str(gts[i].get("target_item")))
        if ti is None:
            continue
        rank = 0
        if lists.get(i):
            fused = F.fuse([(l[0], l[1]) for l in lists[i]], "zmax", TOP)
            fids = fused[0] if isinstance(fused, tuple) else fused
            h = np.where(np.asarray(fids) == ti)[0]
            rank = int(h[0]) + 1 if h.size else 0
        texts = list(parsed[i]["guesses"].values())
        seen = hist.get(str(gts[i].get("user_id")), set())
        rows.append({"key": df["key"].iloc[i], "rank_fused": rank,
                     "distinct_guesses": len({_norm(t) for t in texts}),
                     "copied_seen": sum(1 for t in texts if _norm(t) in seen),
                     "n_guesses": len(texts)})
    R = pd.DataFrame(rows)
    s = stats(R["rank_fused"].tolist())
    out = {"label": a.label, "checkpoint": a.checkpoint, "n": len(R), **s,
           "distinct_guesses": float(R["distinct_guesses"].mean()),
           "copied_seen": float(R["copied_seen"].mean()),
           "n_guesses": float(R["n_guesses"].mean())}
    p = ROOT / f"results/rebuttal/slate_eval__{a.label}.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    R.to_parquet(ROOT / f"results/rebuttal/slate_eval__{a.label}_rows.parquet", index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
