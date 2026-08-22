"""GLoSS's own generated queries, scored in our pipeline, to separate the policy from the slate rule.

Their released `genqueries/beauty/llama-8b/*_test_beam5_*numret5.json` holds all 22,363 test users
with `reviewer_id`, `asin` (the held-out target), `seen_asins`, and the 5 beam-search queries. So the
policy comparison needs no checkpoint of theirs and no GPU: we embed their queries with our frozen
retriever, rank against our b14 index (the same 12,094-item 2014 catalogue), and score the same
held-out purchase.

Two aggregation rules are reported for the same queries, because their published Recall@5 is not the
top-5 of one ranked list:

* `slate`  - their rule, read off `calcirmetrics_denseret_dataset_agno.py`: every query retrieves
             with `cutoff=1`, the per-user run is a dict keyed by item id, so the candidate set is
             the DEDUPLICATED union of the m nearest neighbours, at most m items, ordered by each
             item's own query-specific score. Recall@5 over that set is m independent retrievals,
             not five neighbours of one point, and duplicates shrink the set rather than pad it.
* `fused`  - our rule: each query keeps its top-1000 with scores, the lists are fused
             (score-normalised max, and RRF for reference), and the target's rank in that single
             list gives NDCG/Recall at any cutoff.

The gap between the two columns is what the slate rule alone is worth, with policy, retriever and
catalogue all held fixed. `--n-rows` restricts to the same sampled rows our own b14 numbers use so
the two are read side by side; `--n-rows 0` runs all 22,363 users, which is the scope of their
published number.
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


def ndcg(rank: int, k: int) -> float:
    return 1.0 / math.log2(rank + 1) if rank and rank <= k else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-file", default="data/gloss/beauty_llama8b_test.json")
    ap.add_argument("--index-prefix", default="b14")
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-rows", type=int, default=2048,
                    help="0 = every test user, which is their published scope")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()

    gen = json.load(open(ROOT / a.gen_file))
    print(f"{len(gen):,} users in the released file", flush=True)

    idx = ROOT / f"data/processed/{a.index_prefix}_qwen3_embedding_4b"
    ids = np.load(idx / "item_ids.npy", allow_pickle=False)
    pos = {str(x): i for i, x in enumerate(ids.tolist())}
    D = np.asarray(np.load(idx / "item_embeddings.npy", mmap_mode="r"), dtype=np.float32)
    print(f"index {D.shape}", flush=True)

    # Their target must be our target on the same user, otherwise our 2014 rebuild is not their
    # dataset and nothing below is comparable. This is the gate for the whole experiment.
    inter = pd.read_parquet(ROOT / f"data/processed/{a.index_prefix}_interactions.parquet")
    ours = (inter[inter.split == "test"].drop_duplicates("user_id", keep="last")
            .set_index("user_id")["item_id"].astype(str).to_dict())
    same = sum(1 for g in gen if ours.get(str(g["reviewer_id"])) == str(g["asin"]))
    print(f"target agreement with our build: {same:,}/{len(gen):,} = {same/len(gen):.4f}", flush=True)

    rows = gen
    if a.n_rows:
        rng = np.random.RandomState(a.seed)
        keep = np.sort(rng.permutation(len(gen))[:a.n_rows])
        rows = [gen[i] for i in keep]
    rows = [g for g in rows if str(g["asin"]) in pos]
    print(f"scoring {len(rows):,} users", flush=True)

    from amazon_qwen_embedding import EmbeddingClient, query_input
    import fusion as F

    # "Title: X" is their prompt template's own prefix, not part of the query; the retriever should
    # see the same text an item document would carry.
    def clean(q: str) -> str:
        q = str(q or "").strip()
        return q[len("Title:"):].strip() if q.lower().startswith("title:") else q

    flat, owner = [], []
    for i, g in enumerate(rows):
        for q in g["generated_sequences"]:
            flat.append(clean(q))
            owner.append(i)
    print(f"{len(flat):,} queries to embed", flush=True)

    cli = EmbeddingClient()
    qe = np.concatenate([cli.embed([query_input(x) for x in flat[b:b + a.batch]])
                         for b in range(0, len(flat), a.batch)]).astype(np.float32)
    print("embedded", qe.shape, flush=True)

    TOP = 1000
    per_user: dict[int, list] = {}
    for b in range(0, len(flat), a.batch):
        S = qe[b:b + a.batch] @ D.T
        part = np.argpartition(-S, TOP, axis=1)[:, :TOP]
        for j in range(S.shape[0]):
            o = part[j][np.argsort(-S[j, part[j]])]
            per_user.setdefault(owner[b + j], []).append((o, S[j, o]))
        if (b // a.batch) % 20 == 0:
            print(f"  ranked {min(b+a.batch, len(flat)):,}/{len(flat):,}", flush=True)

    hows = ["zmax", "rrf60", "rrf10"]
    out = {"label": a.label, "gen_file": a.gen_file, "index_prefix": a.index_prefix,
           "n": len(rows), "target_agreement": same / len(gen)}
    recs = []
    for i, g in enumerate(rows):
        ti = pos[str(g["asin"])]
        lanes = per_user.get(i, [])
        r = {"user": g["reviewer_id"]}
        # their rule: dedup union of per-query top-1, ordered by each item's own score
        slate: dict[int, float] = {}
        for o, s in lanes:
            slate[int(o[0])] = max(slate.get(int(o[0]), -1e9), float(s[0]))
        order = [k for k, _ in sorted(slate.items(), key=lambda kv: -kv[1])]
        r["slate_size"] = len(order)
        r["slate_rank"] = order.index(ti) + 1 if ti in order else 0
        for h in hows:                     # our rule
            fused = F.fuse([(o, s) for o, s in lanes], h, TOP)
            fused = fused[0] if isinstance(fused, tuple) else fused
            hit = np.where(np.asarray(fused) == ti)[0]
            r[f"rank_{h}"] = int(hit[0]) + 1 if hit.size else 0
        recs.append(r)
    R = pd.DataFrame(recs)

    out["slate_size_mean"] = float(R["slate_size"].mean())
    for name, col in [("slate", "slate_rank")] + [(h, f"rank_{h}") for h in hows]:
        for k in (5, 10, 100):
            out[f"{name}_ndcg{k}"] = float(np.mean([ndcg(x, k) for x in R[col]]))
            out[f"{name}_recall{k}"] = float(np.mean([bool(x) and x <= k for x in R[col]]))
        out[f"{name}_mrr"] = float(np.mean([1.0 / x if x else 0.0 for x in R[col]]))
    p = ROOT / f"results/rebuttal/gloss_in_our_pipeline__{a.label}.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    R.to_parquet(str(p).replace(".json", "_rows.parquet"), index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
