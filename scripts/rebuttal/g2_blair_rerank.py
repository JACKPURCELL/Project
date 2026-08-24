"""G2 extended: re-rank the existing dumps through BLAIR-large.

The queries are not regenerated — every arm's `query_text` was already written by
`dump_artifacts.py`, so swapping the retriever is the only change. That is what makes this a
controlled test of "does the decomposition advantage survive a retriever with a completely
different inductive bias", rather than a new experiment.

G2 already covers two general-purpose encoders (bge-base, e5-large) plus the paper's
Qwen3-Embedding-4B. BLAIR is the interesting third case: it is *domain-specialised*, pretrained to
align review language with Amazon item metadata, and on Amazon-C4 that bias reversed which register
of query works best (review-style rewriting keeps 93% of the raw query's NDCG@100 under BLAIR but
only 43% under Qwen3-Embedding-4B). MIND is out of its domain entirely — news, not products — so a
drop there is expected and is itself the boundary of the claim.

Pool tasks (MIND) rank within each impression's candidate pool; catalog tasks rank the full index.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
RAW = ROOT / "results/rebuttal/raw"


def ndcg_at_k(ranks: np.ndarray, n_pos: int, k: int) -> float:
    hits = ranks[ranks <= k]
    if hits.size == 0:
        return 0.0
    dcg = float(np.sum(1.0 / np.log2(hits + 1.0)))
    ideal = sum(1.0 / math.log2(i + 2.0) for i in range(min(n_pos, k)))
    return dcg / ideal if ideal > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["amazon", "esci", "mind"])
    ap.add_argument("--arms", required=True, help="comma-separated dump names")
    ap.add_argument("--index", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    index = a.index or ROOT / f"data/processed/{a.task}_blair_roberta_large"
    out = a.out or ROOT / f"results/rebuttal/G2_blair_{a.task}.json"

    import torch
    from blair_embedding import BlairEncoder
    ids = np.load(index / "item_ids.npy", allow_pickle=False)
    pos = {str(x): i for i, x in enumerate(ids.tolist())}
    emb = np.load(index / "item_embeddings.npy", mmap_mode="r")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = torch.from_numpy(np.asarray(emb)).to(dev, torch.float32)
    print(f"{a.task}: catalogue {tuple(emb.shape)}", flush=True)

    enc = BlairEncoder(device=dev, dtype="float16")
    # The index directory names the checkpoint but BLAIR_MODEL selects it, so the two can disagree
    # (base is 768-dim, large is 1024). Say so here rather than dying in the matmul.
    probe = enc.encode(["dimension probe"], batch=1).shape[1]
    if probe != emb.shape[1]:
        raise SystemExit(f"encoder is {probe}-dim but {index.name} is {emb.shape[1]}-dim — "
                         f"set BLAIR_MODEL to the checkpoint that built this index")
    results: dict[str, dict] = {}

    for arm in a.arms.split(","):
        p = RAW / f"{a.task}__{arm}.jsonl"
        if not p.exists():
            print(f"  {arm}: missing dump, skipped", flush=True)
            continue
        recs = [json.loads(x) for x in p.open() if x.strip()]
        live = [r for r in recs if r.get("parsed") and r.get("query_text")]
        qe = enc.encode([r["query_text"] for r in live], batch=a.batch)

        per_intent: dict[str, list[float]] = {}
        # Per (row, gold) as well, so a second pass of the same arm can be combined into the
        # best-of-2 the main tables report; the macro alone cannot be combined after the fact.
        per_row: dict[str, float] = {}
        step = 128
        for b in range(0, len(live), step):
            Q = torch.from_numpy(qe[b:b + step]).to(dev, torch.float32)
            S = Q @ D.T
            for j, r in enumerate(live[b:b + step]):
                tgt = [t for t in (r.get("target_ids") or []) if str(t) in pos]
                if not tgt:
                    continue
                s = S[j]
                if r.get("pool_ranked"):  # MIND: rank inside this impression's pool only
                    pool = [str(x) for x in r["pool_ranked"] if str(x) in pos]
                    if not pool:
                        continue
                    pi = torch.tensor([pos[x] for x in pool], device=dev)
                    ps = s[pi]
                    order = {x: k for k, x in enumerate(pool)}
                    tr = np.array(sorted(
                        1 + int((ps > ps[order[str(t)]]).sum().item())
                        for t in tgt if str(t) in order), dtype=np.int64)
                else:
                    tr = np.array(sorted(
                        1 + int((s > s[pos[str(t)]]).sum().item()) for t in tgt), dtype=np.int64)
                if tr.size == 0:
                    continue
                # row_id is not always an int (Beauty uses "<user>|<item>"), and nothing here
                # needs it — the macro is over intents, not rows.
                # ORACLE ROUTING, matching the published Table A.
                #
                # The dump holds every lane scored on every row (4x the samples for a per-intent
                # arm). Bucketing those by lane and averaging is *not* the published protocol —
                # it scores each row through three lanes that were never meant for it, which
                # penalises decomposition by construction and made MIND's margin come out
                # negative. The published macro routes each row to its gold lane and averages the
                # per-intent means; a single-query arm has one query per row, so every row is
                # kept and bucketed by its gold intent.
                lane = str(r.get("intent") or "single")
                gold = str(r.get("gold_intent") or lane)
                if lane != "single" and lane != gold:
                    continue
                v = ndcg_at_k(tr, len(tr), 10)
                per_intent.setdefault(gold, []).append(v)
                per_row[f'{r["row_id"]}|{gold}'] = v
            del S
        # MACRO over intents, matching the published averaging
        macro10 = float(np.mean([np.mean(v) for v in per_intent.values()])) if per_intent else 0.0
        results[arm] = {"macro_ndcg10": macro10,
                        "per_intent": {k: float(np.mean(v)) for k, v in per_intent.items()},
                        "n_scored": sum(len(v) for v in per_intent.values()),
                        "per_row": per_row}
        print(f"  {arm:<22} macro@10 {macro10:.4f}  "
              + " ".join(f"{k}={np.mean(v):.4f}" for k, v in sorted(per_intent.items())),
              flush=True)

    # The Qwen column comes free: `dump_artifacts.py` already stored `target_global_ranks` under
    # Qwen3-Embedding-4B for these exact rows. Recomputing the same statistic from those ranks
    # means the two columns differ ONLY by the encoder — no re-sampling, no re-generation, no
    # protocol drift.
    print("\nQwen3-Embedding-4B, same rows and same statistic, from the stored ranks:")
    for arm in a.arms.split(","):
        p = RAW / f"{a.task}__{arm}.jsonl"
        if not p.exists():
            continue
        per: dict[str, list[float]] = {}
        for r in (json.loads(x) for x in p.open() if x.strip()):
            if not r.get("parsed"):
                continue
            tr = np.array(sorted(int(x) for x in (r.get("target_global_ranks") or []) if x),
                          dtype=np.int64)
            if tr.size == 0:
                continue
            lane = str(r.get("intent") or "single")
            gold = str(r.get("gold_intent") or lane)
            if lane != "single" and lane != gold:   # oracle routing, as above
                continue
            per.setdefault(gold, []).append(ndcg_at_k(tr, len(tr), 10))
        if per:
            m = float(np.mean([np.mean(v) for v in per.values()]))
            results.setdefault(arm, {})["qwen_macro_ndcg10"] = m
            print(f"  {arm:<22} macro@10 {m:.4f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
