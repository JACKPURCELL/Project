"""The Rec-R1 comparison table: trained multi-lane vs their published numbers, per domain.

Two columns on purpose. Without the raw query is the method's own number and the fair comparison
against their rewrite-only system. With the raw query fused in is the deployable system — reported
for both sides, since they could fuse it too, and zero-shot that erased our advantage entirely
(raw+ours 23.90 vs raw+theirs 24.42, p=0.13).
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
D = ["Games", "Baby", "Office", "Sports"]
PRETTY = {"Games": "Video Games", "Baby": "Baby", "Office": "Office", "Sports": "Sports"}
V4 = ["rev_use", "rev_problem", "rev_spec", "rev_compare"]
RECR1 = {"BLAIR-large (raw query)": [24.86, 22.44, 18.92, 24.54],
         "Rec-R1-3B + BLAIR-large": [26.51, 27.04, 23.10, 27.40]}


def load(name):
    p = RAW / f"c4blair__{name}.jsonl"
    if not p.exists() or not p.with_suffix(".npz").exists():
        return None
    return ([json.loads(x) for x in p.open() if x.strip()],
            np.load(p.with_suffix(".npz"), allow_pickle=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/rebuttal/C4_blair_posttrain.md")
    ap.add_argument("--index", type=Path,
                    default=ROOT / "data/processed/c4_blair_roberta_large")
    a = ap.parse_args()

    rw, rv, v4, tr = load("raw"), load("rev_single"), load("v4"), load("trained_v4")
    if rw is None or tr is None:
        sys.exit("need the raw and trained_v4 dumps")
    qo = [r["qid"] for r in sorted(rw[0], key=lambda r: r["row"])]
    pos = {q: i for i, q in enumerate(qo)}
    ids = np.load(a.index / "item_ids.npy")
    P = {str(x): i for i, x in enumerate(ids)}
    tgt = {r["qid"]: r["target"] for r in rw[0]}
    tix = [P.get(tgt.get(q)) for q in qo]

    def merged(dumps, lanesets):
        n = len(pos)
        out = np.zeros(n, np.int64)
        tabs = []
        for (recs, npz), lanes in zip(dumps, lanesets):
            loc = {pos[r["qid"]]: r["row"] for r in recs if r["qid"] in pos}
            tabs.append((npz["topk"], npz["score"].astype(np.float32),
                         npz["lane"], npz["row"], loc, lanes))
        for i in range(n):
            pool: dict[int, float] = {}
            for tk, sc, lane_of, row_of, loc, lanes in tabs:
                lo = loc.get(i)
                if lo is None:
                    continue
                for j in np.where(row_of == lo)[0]:
                    if str(lane_of[j]) not in lanes or tk[j][0] < 0:
                        continue
                    s = sc[j]
                    z = (s - s.mean()) / max(s.std(), 1e-6)
                    for it, zz in zip(tk[j], z):
                        if zz > pool.get(int(it), -1e9):
                            pool[int(it)] = float(zz)
            ti = tix[i]
            if not pool or ti is None or ti not in pool:
                continue
            rk = 1 + sum(1 for v in pool.values() if v > pool[ti])
            out[i] = rk if rk <= 1000 else 0
        return out

    arms = {"raw query (their baseline)": A.per_row(rw[0], "raw", pos)}
    if rv:
        arms["their method: 1 review rewrite (zero-shot)"] = A.per_row(rv[0], "rev_single", pos)
        arms["raw + their rewrite"] = merged([(rw[0], rw[1]), (rv[0], rv[1])],
                                             [{"raw"}, {"rev_single"}])
    if v4:
        arms["ours: 4 lanes, zero-shot"] = A.fuse_zmax(v4[1], v4[0], pos, tix, set(V4))
    arms["**ours: 4 lanes, TRAINED**"] = A.fuse_zmax(tr[1], tr[0], pos, tix, set(V4))
    arms["**raw + ours TRAINED**"] = merged([(rw[0], rw[1]), (tr[0], tr[1])],
                                            [{"raw"}, set(V4)])

    import pandas as pd
    df = pd.read_csv(SCRATCH / "c4_test.csv")
    cat = {}
    for line in (SCRATCH / "c4_items_1M.jsonl").open():
        try:
            o = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        cat[o["item_id"]] = o.get("category", "")
    dom = np.array([cat.get(tgt[q], "") for q in qo])

    def nd(v, mask):
        return 100.0 * float(np.mean([A.ndcg(x, 100) for x in v[mask]]))

    L: list[str] = []
    W = L.append
    W(f"# Amazon-C4 after training — BLAIR-large, Rec-R1's held-out domains "
      f"({len(qo):,} queries)\n")
    W("NDCG@100 x100. Cross-domain split: trained on the other 27 categories, tested only on "
      "these four.\n")
    W("\n| arm | " + " | ".join(PRETTY[d] for d in D) + " | all |")
    W("|---|" + "---|" * (len(D) + 1))
    for k, v in arms.items():
        W(f"| {k} | " + " | ".join(f"{nd(v, dom == d):.2f}" for d in D)
          + f" | {nd(v, np.ones(len(v), bool)):.2f} |")
    for k, row in RECR1.items():
        W(f"| _Rec-R1 paper: {k}_ | " + " | ".join(f"_{x:.2f}_" for x in row) + " | _—_ |")

    W("\n## Paired bootstrap (10,000 resamples, all four domains pooled)\n")
    W("| comparison | Δ NDCG@100 x100 | 95% CI | p |")
    W("|---|---|---|---|")
    rng = np.random.default_rng(0)
    n = len(qo)
    idx = rng.integers(0, n, size=(10000, n))
    vec = {k: np.array([A.ndcg(x, 100) for x in v]) for k, v in arms.items()}
    pairs = [("**ours: 4 lanes, TRAINED**", "raw query (their baseline)"),
             ("**ours: 4 lanes, TRAINED**", "ours: 4 lanes, zero-shot"),
             ("**ours: 4 lanes, TRAINED**", "their method: 1 review rewrite (zero-shot)"),
             ("**raw + ours TRAINED**", "raw + their rewrite"),
             ("**raw + ours TRAINED**", "raw query (their baseline)")]
    for x, y in pairs:
        if x not in vec or y not in vec:
            continue
        d = vec[x] - vec[y]
        bs = d[idx].mean(1) * 100
        lo, hi = np.percentile(bs, [2.5, 97.5])
        pv = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        W(f"| {x} vs {y} | {d.mean()*100:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {pv:.4f} |")

    W("\n## Per lane, trained vs zero-shot\n")
    W("| lane | zero-shot | trained | parse (trained) |")
    W("|---|---|---|---|")
    for ln in V4:
        z = A.per_row(v4[0], ln, pos) if v4 else None
        t = A.per_row(tr[0], ln, pos)
        pr = float(np.mean([r["parsed"] for r in tr[0] if r["lane"] == ln]))
        W(f"| {ln} | {(nd(z, np.ones(len(t), bool)) if z is not None else float('nan')):.2f} | "
          f"{nd(t, np.ones(len(t), bool)):.2f} | {pr:.3f} |")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
