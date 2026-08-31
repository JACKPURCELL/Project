"""Does the trained Beauty policy transfer to an Amazon category it never saw?

Test C in the plan: no retraining. The same policy checkpoint that was trained on Beauty generates
queries for Video Games / Clothing rows, and those queries are ranked against that category's own
catalogue. If the margin over the single-query arm survives, what the policy learned is *how to
decompose a purchase history by intent*, not Beauty product vocabulary — which is a much stronger
claim than per-category training, and it decides whether to train per category (A) or jointly (B).

Arms are generated from the prompts the category prep already wrote, so the intent rules,
thresholds and prompt text are byte-identical to Beauty's.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]
BASE = "Qwen/Qwen3-4B-Instruct-2507"


METRICS = ("ndcg10", "ndcg100", "recall10", "recall100")


def ndcg_at_k(ranks: np.ndarray, n_pos: int, k: int) -> float:
    hits = ranks[ranks <= k]
    if hits.size == 0:
        return 0.0
    dcg = float(np.sum(1.0 / np.log2(hits + 1.0)))
    ideal = sum(1.0 / math.log2(i + 2.0) for i in range(min(n_pos, k)))
    return dcg / ideal if ideal > 0 else 0.0


def all_metrics(ranks: np.ndarray) -> dict[str, float]:
    """Every row here has exactly one target, so the rank determines all four numbers.

    The rank itself is what gets stored per row — an earlier version kept only NDCG@10, and a
    zero there is any rank past 10, so @100 could not be recovered without regenerating.
    """
    n = len(ranks)
    return {"ndcg10": ndcg_at_k(ranks, n, 10), "ndcg100": ndcg_at_k(ranks, n, 100),
            "recall10": float(np.mean(ranks <= 10)), "recall100": float(np.mean(ranks <= 100))}


def _load(prefix: str, kind: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / f"data/processed/{prefix}_{kind}/test-*.parquet")))
    if not files:
        raise SystemExit(f"no test parquet under {prefix}_{kind}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["intent"] = df["extra_info"].apply(lambda x: x.get("intent", "single"))
    df["key"] = df["extra_info"].apply(lambda x: f'{x["user_id"]}|{x["target_item"]}')
    return df


def sample_rows(prefix: str, arm: str, n: int, seed: int):
    """Both arms are restricted to the SAME (user, target) pairs.

    The first version sampled each arm independently: n rows per intent for per-intent (4n rows)
    and n rows total for single-query, which left only 82 shared pairs out of 2,048 — the
    decomposition margin was being computed on two different row sets, and its bootstrap on almost
    nothing. Keys are therefore drawn once, stratified by intent, and both arms read those keys.
    """
    multi = _load(prefix, "multi_intent")
    single = _load(prefix, "single_query")
    shared = set(multi["key"]) & set(single["key"])
    rng = np.random.RandomState(seed)
    keys: set[str] = set()
    for it, g in multi[multi["key"].isin(shared)].groupby("intent", sort=True):
        k = g["key"].drop_duplicates().to_numpy()
        keys.update(k[np.sort(rng.permutation(len(k))[:min(n, len(k))])].tolist())
    if arm == "perintent":
        return multi[multi["key"].isin(keys)].reset_index(drop=True)
    return single[single["key"].isin(keys)].drop_duplicates("key").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--index-prefix", default=None,
                    help="catalogue index to rank against; defaults to --prefix")
    ap.add_argument("--arm", choices=["perintent", "single", "concat"], required=True)
    ap.add_argument("--checkpoint", default=BASE)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-per-intent", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--max-tokens", type=int, default=400)
    # A second generation pass for the best-of-2 rows. --seed also picks the row sample, so the
    # sampling seed is separate: the two passes have to see the identical (user, target, intent)
    # keys or the per-row pairing is meaningless.
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gen-seed", type=int, default=None,
                    help="sampling seed; defaults to --seed. Row selection is unaffected.")
    a = ap.parse_args()

    df = sample_rows(a.prefix, "perintent" if a.arm == "concat" else a.arm, a.n_per_intent, a.seed)
    print(f"{len(df):,} rows | intents {df.intent.value_counts().to_dict()}", flush=True)

    if a.arm == "concat":
        # The no-generation floor: the raw context blocks used directly as the query, no model in
        # the loop. The spans are keyed by task family, and these catalogues share Beauty's prompt
        # template byte for byte, so "amazon" is passed rather than the prefix.
        texts = ["" for _ in range(len(df))]
    else:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(a.checkpoint)
        prompts = [tok.apply_chat_template(list(p), tokenize=False, add_generation_prompt=True)
                   for p in df["prompt"]]
        llm = LLM(model=a.checkpoint, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
                  max_model_len=4096, enforce_eager=True, seed=a.seed)
        gen = llm.generate(prompts, SamplingParams(
            temperature=a.temperature, top_p=1.0 if a.temperature == 0 else 0.95,
            max_tokens=a.max_tokens,
            seed=(a.gen_seed if a.gen_seed is not None else a.seed) if a.temperature > 0 else None))
        texts = [g.outputs[0].text for g in gen]
        del llm

    import re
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

    if a.arm == "concat":
        import common as _C
        queries = [_C.concat_context("amazon", {"prompt": list(pr)}) for pr in df["prompt"]]
    else:
        queries = [parse(t) for t in texts]
    parsed = [bool(q) for q in queries]
    print(f"parse {np.mean(parsed):.3f}", flush=True)

    # Truncated-history variants carry their own row prefix but share the original catalogue,
    # so which rows to read and which index to rank against have to be separable.
    idx = ROOT / f"data/processed/{a.index_prefix or a.prefix}_qwen3_embedding_4b"
    ids = np.load(idx / "item_ids.npy", allow_pickle=False)
    pos = {str(x): i for i, x in enumerate(ids.tolist())}
    emb = np.load(idx / "item_embeddings.npy", mmap_mode="r")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = torch.from_numpy(np.asarray(emb)).to(dev, torch.float32)

    cli = EmbeddingClient()
    live = [i for i, q in enumerate(queries) if q]
    qe = np.concatenate([cli.embed([query_input(queries[i]) for i in live[b:b + 128]])
                         for b in range(0, len(live), 128)]) if live else np.zeros((0, D.shape[1]))

    gts = [json.loads(x["ground_truth"]) for x in df["reward_model"]]
    per: dict[str, list[float]] = {}
    # Keep the per-row values, not just the means: the arms are paired on (user, target, intent),
    # so a paired bootstrap over rows is the only way to say whether a margin is real. The first
    # version of this script stored aggregates only and could not support any significance claim.
    rowvals: list[dict] = []
    step = 128
    for b in range(0, len(live), step):
        Q = torch.from_numpy(qe[b:b + step]).to(dev, torch.float32)
        S = Q @ D.T
        for j, i in enumerate(live[b:b + step]):
            g = gts[i]
            tgt = [str(g.get("target_item"))] if g.get("target_item") else []
            tgt = [t for t in tgt if t in pos]
            if not tgt:
                continue
            s = S[j]
            tr = np.array(sorted(1 + int((s > s[pos[t]]).sum().item()) for t in tgt), np.int64)
            mv = all_metrics(tr)
            # A single-query row stands in for every intent that fired on that purchase, so it is
            # credited to each of them — the same attribution the paper's per-intent column for
            # the single-query arm uses. A per-intent row belongs to exactly one.
            labels = (g.get("active_intents") or [str(df["intent"].iloc[i])]) \
                if str(df["intent"].iloc[i]) == "single" else [str(df["intent"].iloc[i])]
            key = f'{g.get("user_id")}|{g.get("target_item")}'
            for lab in labels:
                per.setdefault(str(lab), []).append(mv)
            rowvals.append({"key": key, "intent": str(df["intent"].iloc[i]),
                            "labels": ",".join(str(x) for x in labels),
                            "rank": int(tr[0]), "query": queries[i], **mv})
        del S

    def macro_of(m: str) -> float:
        return float(np.mean([np.mean([x[m] for x in v]) for v in per.values()])) if per else 0.0

    out = {"label": a.label, "prefix": a.prefix, "arm": a.arm, "checkpoint": a.checkpoint,
           "parse": float(np.mean(parsed)),
           # `macro_ndcg10` is kept under its old name so every existing reader still works.
           "macro_ndcg10": macro_of("ndcg10"),
           **{f"macro_{m}": macro_of(m) for m in METRICS},
           "per_intent": {k: float(np.mean([x["ndcg10"] for x in v]))
                          for k, v in sorted(per.items())},
           "per_intent_all": {k: {m: float(np.mean([x[m] for x in v])) for m in METRICS}
                              for k, v in sorted(per.items())},
           "n": {k: len(v) for k, v in sorted(per.items())}}
    p = ROOT / f"results/rebuttal/transfer_{a.prefix}__{a.label}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    pd.DataFrame(rowvals).to_parquet(
        ROOT / f"results/rebuttal/transfer_{a.prefix}__{a.label}_rows.parquet", index=False)
    print(json.dumps(out, indent=2))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
