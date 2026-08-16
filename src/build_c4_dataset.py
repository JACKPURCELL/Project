"""Build Amazon-C4 multi-facet GRPO rows.

**Amazon-C4 ships no train split.** The HuggingFace repo is exactly three files — `README.md`,
`sampled_item_metadata_1M.jsonl` and `test.csv` — so the 21,223 queries have to be partitioned here
and that partition has to be stated in the paper. Splitting is by `qid` with a fixed seed; the
held-out test queries are never seen in training.

Splitting by query is safe on this dataset in a way it would not be on Beauty or MIND: there is no
user history to leak across splits (20,838 distinct users over 21,223 queries, 1.7% repeat) and
targets are near-unique (20,463 distinct). The catalogue is shared by construction, as it is in
every full-catalogue retrieval setup.

One row per (query, facet). `--facet-set` picks which lane set to train, so the zero-shot comparison
decides it rather than this file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c4_prompt as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = Path("/tmp/claude-1000/-home-ubuntu-Project/"
               "bbf96907-d417-4883-9d1f-20e1aa1833bd/scratchpad")

FACET_SETS = {
    "v3": ["object", "function", "constraint", "persona"],
    "v2": ["object", "function", "persona"],
    "v1": ["v1_literal", "v1_category", "v1_constraint"],
    "v4": ["rev_use", "rev_problem", "rev_spec", "rev_compare"],
    "single": ["single"],
    "rev_single": ["rev_single"],
}


def build_prompt(facet: str, query: str):
    if facet == "single":
        return P.build_single_messages(query=query)
    if facet == "rev_single":
        return P.build_rev_single_messages(query=query)
    if facet.startswith("rev_"):
        return P.build_v4_messages(intent=facet, query=query)
    if facet.startswith("v1_"):
        return P.build_v1_messages(intent=facet, query=query)
    return P.build_messages(intent=facet, query=query)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-csv", type=Path, default=SCRATCH / "c4_test.csv")
    ap.add_argument("--pool", type=Path,
                    default=ROOT / "data/processed/c4_qwen3_embedding_4b/item_ids.npy")
    ap.add_argument("--facet-set", default="v3", choices=sorted(FACET_SETS))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--n-train", type=int, default=15000)
    ap.add_argument("--n-valid", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260812)
    ap.add_argument("--cross-domain", action="store_true",
                    help="Rec-R1's split: hold out Games/Baby/Office/Sports entirely")
    ap.add_argument("--items", type=Path, default=SCRATCH / "c4_items_1M.jsonl")
    args = ap.parse_args()
    facets = FACET_SETS[args.facet_set]
    out_dir = args.out_dir or ROOT / (
        f"data/processed/c4_{'xd_' if args.cross_domain else ''}"
        f"multi_facet_{args.facet_set}")

    df = pd.read_csv(args.test_csv)
    pool = {str(x) for x in np.load(args.pool, allow_pickle=False).tolist()}
    before = len(df)
    df = df[df["item_id"].astype(str).isin(pool)].reset_index(drop=True)
    print(f"queries {len(df):,}/{before:,} whose target is in the {len(pool):,}-item index",
          flush=True)

    rng = np.random.default_rng(args.seed)
    if args.cross_domain:
        # Rec-R1 holds out four domains entirely and trains on every other category, so the test
        # set measures domain generalisation rather than held-out queries from the same domains.
        # Our four categories carry exactly 1,722 queries, matching their reported test size.
        cat = {}
        for line in args.items.open():
            try:
                o = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            cat[o["item_id"]] = o.get("category", "")
        held = {"Games", "Baby", "Office", "Sports"}
        dom = df["item_id"].astype(str).map(lambda x: cat.get(x, ""))
        test_q = set(df.loc[dom.isin(held), "qid"].tolist())
        pool = np.asarray(sorted(set(df["qid"]) - test_q))
        perm = rng.permutation(len(pool))
        va = set(pool[perm[:args.n_valid]].tolist())
        tr = set(pool[perm[args.n_valid:]].tolist())
        print(f"cross-domain: test {len(test_q):,} (held-out {sorted(held)}), "
              f"train {len(tr):,}, valid {len(va):,}", flush=True)
    else:
        qids = np.asarray(sorted(df["qid"].unique()))
        perm = rng.permutation(len(qids))
        tr = set(qids[perm[:args.n_train]].tolist())
        va = set(qids[perm[args.n_train:args.n_train + args.n_valid]].tolist())

    def split_of(q):
        return "train" if q in tr else ("valid" if q in va else "test")

    rows: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    for r in df.itertuples(index=False):
        split = split_of(r.qid)
        for facet in facets:
            gt = {"qid": int(r.qid), "query": str(r.query), "facet": facet,
                  "target": str(r.item_id)}
            rows[split].append({
                "data_source": f"c4_multi_facet_{args.facet_set}",
                "prompt": build_prompt(facet, str(r.query)),
                "ability": "c4_retrieval",
                "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
                "extra_info": {"split": split, "qid": int(r.qid), "facet": facet},
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        name = {"train": "train", "valid": "val", "test": "test"}[split]
        for shard, start in enumerate(range(0, max(len(split_rows), 1), 20000)):
            chunk = split_rows[start:start + 20000]
            if not chunk and shard:
                break
            pd.DataFrame(chunk).to_parquet(out_dir / f"{name}-{shard:05d}.parquet", index=False)
        print(f"{split}: {len(split_rows):,} rows", flush=True)

    n_q = int(df["qid"].nunique())
    stats = {"facet_set": args.facet_set, "facets": facets, "seed": args.seed,
             "cross_domain": bool(args.cross_domain),
             "queries": {"train": len(tr), "valid": len(va),
                         "test": n_q - len(tr) - len(va)},
             "rows": {s: len(v) for s, v in rows.items()},
             "note": "Amazon-C4 ships only test.csv; this split is ours and must be disclosed."}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
