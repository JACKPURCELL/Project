"""A1's label-free protocol on a category dataset: no oracle routing anywhere.

The per-intent tables read a gold intent label to decide which lane to score, which is the single
most attackable thing in the paper. This runs the alternative the reviewer would ask for: for every
test purchase, generate **all four** intent queries from the identical context, retrieve with each,
fuse the four ranked lists into one, and score that one list against the purchase that actually
happened. No label is read at any point.

Two details that make it the same protocol as A1 rather than a lookalike:

* the four prompts differ only in the intent fields — the context is rebuilt from the row's own
  prompt and verified to round-trip byte-identically (300/300 on Steam), so purchase history,
  recent purchases and trending context are shared across lanes exactly as A1 required;
* rows are keyed by (user, target), so a purchase that fired three intent rules is one test case
  here, not three.

The single-query arm is the same rows through the single-query prompt, which is what makes the
margin a decomposition margin rather than a difference in row sets.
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

INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]
BASE = "Qwen/Qwen3-4B-Instruct-2507"


def context_of(user_msg: str) -> dict:
    """Pull the shared context back out of a rendered prompt.

    The first line of each block is template boilerplate, not context; including it would make the
    rebuilt prompt duplicate that line. Verified by round-tripping with the row's own intent.
    """
    def block(name: str, nxt: str) -> str:
        m = re.search(rf"\[{name}\]\n(.*?)\n\[{nxt}\]", user_msg, re.S)
        if not m:
            return ""
        return "\n".join(m.group(1).split("\n")[1:]).strip("\n")
    return {"purchase_history": block("PURCHASE HISTORY", "RECENT PURCHASES"),
            "recent_purchases": block("RECENT PURCHASES", "TRENDING CONTEXT"),
            "trending_context": block("TRENDING CONTEXT", "RETRIEVAL DESCRIPTION REQUIREMENTS")}


def load_rows(prefix: str, n: int, seed: int) -> pd.DataFrame:
    """One row per (user, target) — deduplicated, so a purchase with three active intents is one
    test case. Sampled from the intersection with the single-query set so both arms see the same
    purchases."""
    def read(kind):
        fs = sorted(glob.glob(str(ROOT / f"data/processed/{prefix}_{kind}/test-*.parquet")))
        if not fs:
            raise SystemExit(f"no test parquet under {prefix}_{kind}")
        df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        df["key"] = df["extra_info"].apply(lambda x: f'{x["user_id"]}|{x["target_item"]}')
        return df
    multi, single = read("multi_intent"), read("single_query")
    shared = sorted(set(multi["key"]) & set(single["key"]))
    rng = np.random.RandomState(seed)
    keys = set(np.asarray(shared)[np.sort(rng.permutation(len(shared))[:n])].tolist())
    m = multi[multi["key"].isin(keys)].drop_duplicates("key").reset_index(drop=True)
    s = single[single["key"].isin(keys)].drop_duplicates("key").set_index("key")
    m["single_prompt"] = m["key"].map(s["prompt"])
    return m


def ndcg_at_k(rank: int, k: int) -> float:
    return 1.0 / math.log2(rank + 1) if rank and rank <= k else 0.0


def hit(rank: int, k: int) -> float:
    """One target per row, so recall@k and hit-rate@k are the same number."""
    return float(bool(rank) and rank <= k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="which test rows to read")
    ap.add_argument("--index-prefix", default=None,
                    help="which retrieval index to rank against; defaults to --prefix. "
                         "They differ when an alternative row set (e.g. st_all, every "
                         "test purchase rather than only rule-covered ones) shares the "
                         "original catalogue.")
    ap.add_argument("--checkpoint", default=BASE)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-rows", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fusion", default="rrf60",
                    help="comma-separated list of fusion strategies. Generation and retrieval are "
                         "the expensive steps and are shared across them, so asking for all five "
                         "costs no more than asking for one. The first one keeps the flat "
                         "`fused_*` output keys, so existing consumers are unaffected.")
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0.0 is the published protocol and every table's number. A positive value "
                         "draws a second, different pass over the same rows, which is what best-of-k "
                         "over passes is built from.")
    ap.add_argument("--gen-seed", type=int, default=None,
                    help="vLLM's seed. Defaults to --seed. Kept separate because --seed also picks "
                         "which test rows are sampled, and a second pass has to keep the same rows "
                         "while changing the sampling.")
    a = ap.parse_args()

    import fusion as F
    from amazon_multi_intent_prompt import build_messages

    df = load_rows(a.prefix, a.n_rows, a.seed)
    print(f"{len(df):,} purchases (deduplicated by user+target)", flush=True)

    jobs, msgs = [], []
    for i in range(len(df)):
        u = list(df["prompt"].iloc[i])[-1]["content"]
        c = context_of(u)
        for it in INTENTS:
            jobs.append((i, it))
            msgs.append(build_messages(intent=it, **c))
    n_lane = len(msgs)
    for i in range(len(df)):
        jobs.append((i, "single"))
        msgs.append(list(df["single_prompt"].iloc[i]))
    print(f"{n_lane:,} lane generations + {len(df):,} single-query", flush=True)

    # The no-generation floor: the raw context blocks used directly as the query, no LLM in the
    # loop. Taken from common.concat_context rather than from this file's own `context_of`, which
    # drops each block's boilerplate first line — the floor has to stay byte-identical to the
    # published Beauty number to be comparable with it. These datasets use the Amazon template, so
    # the Amazon spans apply unchanged.
    import common as C
    concat_queries = [C.concat_context("amazon", {"prompt": list(df["prompt"].iloc[i])})
                      for i in range(len(df))]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    gen_seed = a.seed if a.gen_seed is None else a.gen_seed
    llm = LLM(model=a.checkpoint, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=4096, enforce_eager=True, seed=gen_seed)
    gen = llm.generate(prompts, SamplingParams(
        temperature=a.temperature, max_tokens=a.max_tokens,
        top_p=1.0 if a.temperature == 0 else 0.95,
        seed=gen_seed if a.temperature > 0 else None))
    texts = [g.outputs[0].text for g in gen]
    del llm

    import torch
    from amazon_qwen_embedding import EmbeddingClient, query_input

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

    queries = [parse(t) for t in texts]
    print(f"parse {np.mean([bool(q) for q in queries]):.3f}", flush=True)
    for i in range(len(df)):          # concat rows ride along the same embed/rank path
        jobs.append((i, "concat"))
        queries.append(concat_queries[i])

    idx = ROOT / f"data/processed/{a.index_prefix or a.prefix}_qwen3_embedding_4b"
    ids = np.load(idx / "item_ids.npy", allow_pickle=False)
    pos = {str(x): i for i, x in enumerate(ids.tolist())}
    D = torch.from_numpy(np.asarray(np.load(idx / "item_embeddings.npy", mmap_mode="r")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = D.to(dev, torch.float32)

    cli = EmbeddingClient()
    live = [i for i, q in enumerate(queries) if q]
    qe = np.concatenate([cli.embed([query_input(queries[i]) for i in live[b:b + 128]])
                         for b in range(0, len(live), 128)]) if live else np.zeros((0, D.shape[1]))

    # top-1000 per generated query, kept as (catalog index, score) for the fuser
    TOP = 1000
    lists: dict[int, list] = {}
    step = 128
    for b in range(0, len(live), step):
        Q = torch.from_numpy(qe[b:b + step]).to(dev, torch.float32)
        S = Q @ D.T
        tk = torch.topk(S, TOP, dim=1)
        for j, i in enumerate(live[b:b + step]):
            lists[i] = [tk.indices[j].cpu().numpy().astype(np.int64),
                        tk.values[j].cpu().numpy().astype(np.float32)]
        del S, tk
        if (b // step) % 8 == 0:
            print(f"  ranked {min(b+step, len(live)):,}/{len(live):,}", flush=True)

    gts = [json.loads(x["ground_truth"]) for x in df["reward_model"]]
    tgt_idx = [pos.get(str(g.get("target_item"))) for g in gts]

    hows = [h.strip() for h in a.fusion.split(",") if h.strip()]

    rows = []
    for i in range(len(df)):
        ti = tgt_idx[i]
        if ti is None:
            continue
        lanes = [lists[k] for k, (r, it) in enumerate(jobs)
                 if r == i and it in INTENTS and k in lists]
        row = {"key": df["key"].iloc[i]}
        for how in hows:                  # same lane lists, one fused ranking per strategy
            rank_f = 0
            if lanes:
                fused = F.fuse([(l[0], l[1]) for l in lanes], how, TOP)
                fused_ids = fused[0] if isinstance(fused, tuple) else fused
                h = np.where(np.asarray(fused_ids) == ti)[0]
                rank_f = int(h[0]) + 1 if h.size else 0
            row[f"rank_fused_{how}"] = rank_f
        row["rank_fused"] = row[f"rank_fused_{hows[0]}"]
        def rank_of(arm: str) -> int:
            k = next((k for k, (r, it) in enumerate(jobs) if r == i and it == arm), None)
            if k not in lists:
                return 0
            h = np.where(lists[k][0] == ti)[0]
            return int(h[0]) + 1 if h.size else 0
        row["rank_single"] = rank_of("single")
        row["rank_concat"] = rank_of("concat")
        rows.append(row)

    R = pd.DataFrame(rows)
    out = {"label": a.label, "prefix": a.prefix, "checkpoint": a.checkpoint,
           "fusion": hows[0], "fusion_all": hows, "n": len(R),
           "temperature": a.temperature, "gen_seed": gen_seed}
    arms = [("fused", "rank_fused"), ("single", "rank_single"), ("concat", "rank_concat")]
    arms += [(f"fused_{how}", f"rank_fused_{how}") for how in hows]
    for name, col in arms:
        if col not in R:
            continue
        out[f"{name}_ndcg10"] = float(np.mean([ndcg_at_k(r, 10) for r in R[col]]))
        out[f"{name}_ndcg100"] = float(np.mean([ndcg_at_k(r, 100) for r in R[col]]))
        out[f"{name}_recall10"] = float(np.mean([hit(r, 10) for r in R[col]]))
        out[f"{name}_recall100"] = float(np.mean([hit(r, 100) for r in R[col]]))
        out[f"{name}_hr10"] = out[f"{name}_recall10"]   # old key, same number
    p = ROOT / f"results/rebuttal/fusion_{a.prefix}__{a.label}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    R.to_parquet(ROOT / f"results/rebuttal/fusion_{a.prefix}__{a.label}_rows.parquet", index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
