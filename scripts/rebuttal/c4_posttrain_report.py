"""The base-vs-trained C4 table, on held-out queries only.

Reads the `c4test__*` dumps written by `chain_c4_posttrain.sh` — all four arms generated from the
same seeded sample of the 5,223 held-out qids — and reports each arm plus the paired bootstrap
against the two references that matter:

    vs raw    does the policy beat handing the shopper's narrative straight to the retriever?
              At zero-shot the 4B lost to it by −0.0104 (p=0.001); this is the question training
              was launched to answer.
    vs base   how much of that came from training rather than from decomposition alone?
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
V1 = ["v1_literal", "v1_category", "v1_constraint"]


def load(name):
    p = RAW / f"c4test__{name}.jsonl"
    if not p.exists() or not p.with_suffix(".npz").exists():
        return None
    return ([json.loads(x) for x in p.open() if x.strip()],
            np.load(p.with_suffix(".npz"), allow_pickle=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/rebuttal/C4_posttrain.md")
    ap.add_argument("--index", type=Path,
                    default=ROOT / "data/processed/c4_qwen3_embedding_4b")
    a = ap.parse_args()

    ref = load("trained_v1") or load("4b_v1")
    if ref is None:
        sys.exit("no v1 dump yet")
    qid_order, seen = [], set()
    for r in sorted(ref[0], key=lambda r: r["row"]):
        if r["qid"] not in seen:
            seen.add(r["qid"])
            qid_order.append(r["qid"])
    pos = {q: i for i, q in enumerate(qid_order)}
    ids = np.load(a.index / "item_ids.npy")
    P = {str(x): i for i, x in enumerate(ids)}
    tgt = {r["qid"]: r["target"] for r in ref[0]}
    tix = [P.get(tgt.get(q)) for q in qid_order]

    arms, lanes = {}, {}
    if (d := load("raw")):
        arms["raw query (floor)"] = A.per_row(d[0], "raw", pos)
    if (d := load("4b_single")):
        arms["base 4B, single query"] = A.per_row(d[0], "single", pos)
    for label, name in (("base 4B, v1 fused", "4b_v1"), ("**trained, v1 fused**", "trained_v1")):
        d = load(name)
        if d is None:
            continue
        arms[label] = A.fuse_zmax(d[1], d[0], pos, tix, set(V1))
        for ln in V1:
            lanes[f"{label} :: {ln}"] = (A.per_row(d[0], ln, pos),
                                         float(np.mean([r["parsed"] for r in d[0]
                                                        if r["lane"] == ln])))

    def vec(v, k):
        return np.array([A.ndcg(x, k) for x in v])

    L, W = [], None
    L = []
    W = L.append
    W(f"# Amazon-C4: base vs trained, held-out queries only ({len(qid_order):,} rows)\n")
    W("Sampled from the 5,223 qids never seen in training. Frozen Qwen3-Embedding-4B over the "
      "1,058,417-item catalogue; lanes fused with zmax, equal weight, nothing tuned.\n")
    W("\n| arm | NDCG@10 | NDCG@100 | R@10 | R@100 | R@1000 |")
    W("|---|---|---|---|---|---|")
    for k, v in arms.items():
        W(f"| {k} | {vec(v,10).mean():.4f} | {vec(v,100).mean():.4f} | "
          f"{float(np.mean((v>0)&(v<=10))):.4f} | {float(np.mean((v>0)&(v<=100))):.4f} | "
          f"{float(np.mean((v>0)&(v<=1000))):.4f} |")

    if lanes:
        W("\n## Per lane\n")
        W("| arm :: lane | NDCG@10 | NDCG@100 | parse |")
        W("|---|---|---|---|")
        for k, (v, pr) in lanes.items():
            W(f"| {k} | {vec(v,10).mean():.4f} | {vec(v,100).mean():.4f} | {pr:.3f} |")

    rng = np.random.default_rng(0)
    n = len(qid_order)
    idx = rng.integers(0, n, size=(10000, n))
    pairs = [(a_, b_) for a_ in ("**trained, v1 fused**",)
             for b_ in ("raw query (floor)", "base 4B, v1 fused", "base 4B, single query")
             if a_ in arms and b_ in arms]
    if pairs:
        W("\n## Paired bootstrap (10,000 resamples over rows)\n")
        W("| comparison | k | Δ | 95% CI | p |")
        W("|---|---|---|---|---|")
        for a_, b_ in pairs:
            for k in (10, 100):
                d = vec(arms[a_], k) - vec(arms[b_], k)
                bs = d[idx].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                pv = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
                W(f"| {a_} vs {b_} | {k} | {d.mean():+.4f} | "
                  f"[{lo:+.4f}, {hi:+.4f}] | {pv:.4f} |")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
