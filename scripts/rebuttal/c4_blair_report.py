"""Amazon-C4 through BLAIR-large, per domain, against Rec-R1's published numbers.

Rec-R1 Table 2 (NDCG@100, four held-out domains, original unmodified query as the BLAIR-large
baseline). Our `raw` row is definitionally the same quantity, so the first table here is a
pipeline check before anything else is read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
import c4_analysis as A  # noqa: E402

RAW = ROOT / "results/rebuttal/raw"
SCRATCH = Path("/tmp/claude-1000/-home-ubuntu-Project/"
               "bbf96907-d417-4883-9d1f-20e1aa1833bd/scratchpad")
DOMAINS = ["Games", "Baby", "Office", "Sports"]
PRETTY = {"Games": "Video Games", "Baby": "Baby", "Office": "Office", "Sports": "Sports"}

# Rec-R1, Table 2, NDCG@100 x100.
RECR1 = {
    "BLAIR-large (raw query)": {"Games": 24.86, "Baby": 22.44, "Office": 18.92, "Sports": 24.54},
    "Rec-R1-3B + BLAIR-large": {"Games": 26.51, "Baby": 27.04, "Office": 23.10, "Sports": 27.40},
}

V1 = ["v1_literal", "v1_category", "v1_constraint"]
V4 = ["rev_use", "rev_problem", "rev_spec", "rev_compare"]


def load(name):
    p = RAW / f"c4blair__{name}.jsonl"
    if not p.exists() or not p.with_suffix(".npz").exists():
        return None
    return ([json.loads(x) for x in p.open() if x.strip()],
            np.load(p.with_suffix(".npz"), allow_pickle=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/rebuttal/C4_blair.md")
    ap.add_argument("--index", type=Path,
                    default=ROOT / "data/processed/c4_blair_roberta_large")
    a = ap.parse_args()

    ref = load("raw")
    if ref is None:
        sys.exit("no raw dump yet")
    qid_order = [r["qid"] for r in sorted(ref[0], key=lambda r: r["row"])]
    pos = {q: i for i, q in enumerate(qid_order)}
    ids = np.load(a.index / "item_ids.npy")
    P = {str(x): i for i, x in enumerate(ids)}
    tgt = {r["qid"]: r["target"] for r in ref[0]}
    tix = [P.get(tgt.get(q)) for q in qid_order]

    import pandas as pd
    df = pd.read_csv(SCRATCH / "c4_test.csv")
    cat = {}
    for line in (SCRATCH / "c4_items_1M.jsonl").open():
        try:
            o = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        cat[o["item_id"]] = o.get("category", "")
    dom = {int(r.qid): cat.get(r.item_id, "") for r in df.itertuples(index=False)}
    dom_of_row = np.array([dom.get(q, "") for q in qid_order])

    arms: dict[str, np.ndarray] = {}
    if (d := load("raw")):
        arms["raw query (= their baseline)"] = A.per_row(d[0], "raw", pos)
    if (d := load("rev_single")):
        arms["review rewrite, 1 query (their method)"] = A.per_row(d[0], "rev_single", pos)
    if (d := load("single")):
        arms["listing rewrite, 1 query"] = A.per_row(d[0], "single", pos)
    if (d := load("v4")):
        arms["**review, 4 lanes fused (ours)**"] = A.fuse_zmax(d[1], d[0], pos, tix, set(V4))
    if (d := load("v1")):
        arms["**listing, 3 lanes fused (ours)**"] = A.fuse_zmax(d[1], d[0], pos, tix, set(V1))

    def nd(v, mask, k=100):
        return 100.0 * float(np.mean([A.ndcg(x, k) for x in v[mask]]))

    L: list[str] = []
    W = L.append
    W(f"# Amazon-C4 through BLAIR-large, Rec-R1's held-out domains ({len(qid_order):,} queries)\n")
    W("NDCG@100 x100, the metric and cutoff Rec-R1 reports. Four domains held out; the catalogue "
      "is the full 1,058,417 items; documents are the dataset's own `metadata` field unmodified.\n")

    W("\n## Pipeline check — our raw query vs their published baseline\n")
    W("| | " + " | ".join(PRETTY[d] for d in DOMAINS) + " |")
    W("|---|" + "---|" * len(DOMAINS))
    base = arms.get("raw query (= their baseline)")
    if base is not None:
        W("| **ours: raw query** | " + " | ".join(
            f"{nd(base, dom_of_row == d):.2f}" for d in DOMAINS) + " |")
    W("| Rec-R1 paper: BLAIR-large baseline | " + " | ".join(
        f"{RECR1['BLAIR-large (raw query)'][d]:.2f}" for d in DOMAINS) + " |")
    if base is not None:
        W("| difference | " + " | ".join(
            f"{nd(base, dom_of_row == d) - RECR1['BLAIR-large (raw query)'][d]:+.2f}"
            for d in DOMAINS) + " |")
    W("\nThese two rows are the same quantity computed twice. A large gap means our index, pooling "
      "or document format differs from theirs, and every row below inherits that error.\n")

    W("\n## All arms, per domain\n")
    W("| arm | " + " | ".join(PRETTY[d] for d in DOMAINS) + " | all |")
    W("|---|" + "---|" * (len(DOMAINS) + 1))
    for k, v in arms.items():
        W(f"| {k} | " + " | ".join(f"{nd(v, dom_of_row == d):.2f}" for d in DOMAINS)
          + f" | {nd(v, np.ones(len(v), bool)):.2f} |")
    for k, row in RECR1.items():
        W(f"| _Rec-R1 paper: {k}_ | " + " | ".join(f"_{row[d]:.2f}_" for d in DOMAINS) + " | _—_ |")

    if base is not None:
        W("\n## Paired bootstrap vs the raw query, all four domains pooled\n")
        W("| arm | Δ NDCG@100 x100 | 95% CI | p |")
        W("|---|---|---|---|")
        rng = np.random.default_rng(0)
        n = len(qid_order)
        idx = rng.integers(0, n, size=(10000, n))
        b = np.array([A.ndcg(x, 100) for x in base])
        for k, v in arms.items():
            if v is base:
                continue
            d = np.array([A.ndcg(x, 100) for x in v]) - b
            bs = d[idx].mean(1) * 100
            lo, hi = np.percentile(bs, [2.5, 97.5])
            pv = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
            W(f"| {k} | {d.mean()*100:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {pv:.4f} |")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
