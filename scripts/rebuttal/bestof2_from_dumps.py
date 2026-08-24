"""best-of-2 over two generation passes, computed from the artefact dumps.

Pass 1 is the published greedy dump; pass 2 is the same arm re-generated at temperature. For each
shopper the fused (score-normalised max) ranking is built separately from each pass and the better rank
is kept.

This selection reads the held-out target, so it is an oracle ceiling on what a second sample could buy,
not a servable protocol - at inference nobody knows which pass was right. It is labelled that way in the
output. The label-free counterpart, fusing both passes' lanes into one list, is reported next to it.

Fusion differs by task because the candidate space does: Amazon fuses the stored top-1000 lists over the
44k catalogue, MIND fuses the impression pool scores, which the dump stores in full. MIND's ground truth
is several clicked articles rather than one purchase, so its NDCG is the multi-positive form and its
"rank" is the best-ranked target.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np


def load(stem):
    rows = [json.loads(l) for l in open(f"{stem}.jsonl") if l.strip()]
    try:
        z = np.load(f"{stem}.npz", allow_pickle=True)
        npz = {k: z[k] for k in z.files}
    except Exception:  # noqa: BLE001
        npz = {}
    return rows, npz


def _rrf(lists, k0=60):
    """Reciprocal rank fusion, the strategy the label-free table fixes."""
    acc = {}
    for ids in lists:
        for r, x in enumerate(ids, start=1):
            acc[x] = acc.get(x, 0.0) + 1.0 / (k0 + r)
    return acc


def fused_ranks_amazon(rows, npz, how="zmax"):
    """Fuse each lane's stored top-1000, then the target's rank in the merged list."""
    idx, sc = npz["topk_idx"], npz["topk_score"].astype(np.float32)
    by_row = defaultdict(list)
    tgt = {}
    for i, r in enumerate(rows):
        # a purchase that fires two rules is sampled twice, once per gold intent, and carries its own
        # four lanes each time; keying on row_id alone would merge the two instances into eight lanes
        key = (r["row_id"], r.get("gold_intent"))
        by_row[key].append(i)
        tgt[key] = json.loads(r["target_ids"].replace("'", '"'))[0] if isinstance(r["target_ids"], str) else r["target_ids"][0]
    out = {}
    for key, ii in by_row.items():
        if how == "rrf60":
            acc = _rrf([idx[i].tolist() for i in ii])
        else:
            acc = {}
            for i in ii:
                s = sc[i]
                mu, sd = float(s.mean()), float(s.std()) or 1e-6
                z = (s - mu) / sd
                for x, v in zip(idx[i].tolist(), z.tolist()):
                    if v > acc.get(x, -1e9):
                        acc[x] = v
        # the target's catalogue index is not stored, so recover it from any lane that retrieved it
        t_idx = None
        for i in ii:
            gr = json.loads(rows[i]["target_global_ranks"]) if isinstance(rows[i]["target_global_ranks"], str) else rows[i]["target_global_ranks"]
            if gr and gr[0] and gr[0] <= 1000:
                t_idx = int(idx[i][gr[0] - 1])
                break
        if t_idx is None or t_idx not in acc:
            out[key] = 0
            continue
        out[key] = 1 + sum(1 for v in acc.values() if v > acc[t_idx])
    return out


def fused_ranks_mind(rows, how="zmax"):
    """zmax over the impression pool scores; rank of the best-placed clicked article."""
    by_row = defaultdict(list)
    for r in rows:
        by_row[(r["row_id"], r.get("gold_intent"))].append(r)
    out = {}
    for key, rs in by_row.items():
        def _ids(r):
            v = r["pool_ranked"]
            return json.loads(v.replace("'", '"')) if isinstance(v, str) else v
        if how == "rrf60":
            acc = _rrf([_ids(r) for r in rs])
        else:
            acc = {}
            for r in rs:
                ids = _ids(r)
                s = np.asarray(json.loads(r["pool_scores"]) if isinstance(r["pool_scores"], str)
                               else r["pool_scores"], dtype=np.float32)
                mu, sd = float(s.mean()), float(s.std()) or 1e-6
                for x, v in zip(ids, ((s - mu) / sd).tolist()):
                    if v > acc.get(x, -1e9):
                        acc[x] = v
        tg = json.loads(rs[0]["target_ids"].replace("'", '"')) if isinstance(rs[0]["target_ids"], str) else rs[0]["target_ids"]
        order = [x for x, _ in sorted(acc.items(), key=lambda kv: -kv[1])]
        where = {x: i + 1 for i, x in enumerate(order)}
        # MIND's ground truth is every article the reader clicked in that impression, so the row keeps
        # all of their ranks and the metrics below use the multi-positive NDCG the A1 tables use.
        out[key] = ([where[t] for t in tg if t in where], len(tg))
    return out


MISS = 10 ** 9


def _ndcg(ranks, n_pos, k):
    """Binary-relevance NDCG@k from the positives' 1-based ranks - `common.ndcg_from_ranks`."""
    hits = [x for x in ranks if x <= k]
    if not hits:
        return 0.0
    dcg = sum(1.0 / math.log2(x + 1.0) for x in hits)
    ideal = sum(1.0 / math.log2(i + 2.0) for i in range(min(n_pos, k)))
    return dcg / ideal if ideal > 0 else 0.0


def stats(rows, ks=(5, 10, 100)):
    """`rows` is a list of either a single rank (0 = miss) or a (ranks, n_pos) pair."""
    norm = [([x] if x else [MISS], 1) if not isinstance(x, tuple)
            else ((x[0] or [MISS]), x[1]) for x in rows]
    o = {}
    for k in ks:
        o[f"R@{k}"] = float(np.mean([np.mean([r <= k for r in rr]) for rr, _ in norm]))
        o[f"N@{k}"] = float(np.mean([_ndcg(rr, np_, k) for rr, np_ in norm]))
    o["MRR"] = float(np.mean([1.0 / min(rr) for rr, _ in norm]))
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["amazon", "mind"])
    ap.add_argument("--pass1", required=True, help="dump stem of the greedy pass")
    ap.add_argument("--pass2", required=True, help="dump stem of the sampled pass")
    ap.add_argument("--fusion", default="zmax", choices=["zmax", "rrf60"],
                    help="rrf60 is what the label-free table fixes; zmax is the appendix grid's best")
    a = ap.parse_args()

    r1, n1 = load(a.pass1)
    r2, n2 = load(a.pass2)
    f = ((lambda rows, npz: fused_ranks_amazon(rows, npz, a.fusion)) if a.task == "amazon"
         else (lambda rows, npz: fused_ranks_mind(rows, a.fusion)))
    p1 = f(r1, n1)
    p2 = f(r2, n2)
    keys = sorted(set(p1) & set(p2))
    v1 = [p1[k] for k in keys]
    v2 = [p2[k] for k in keys]
    def _key(x):
        """Which pass to keep for this shopper: the one that ranks a target highest."""
        return min(x[0]) if isinstance(x, tuple) else (x or MISS)
    best = [x if _key(x) <= _key(y) else y for x, y in zip(v1, v2)]
    print(f"\n{a.task}  fusion={a.fusion}  n={len(keys):,}")
    hdr = ["R@5", "N@5", "R@10", "N@10", "R@100", "MRR"]
    print(f"{'arm':44s} " + " ".join(f"{h:>8s}" for h in hdr))
    for nm, v in (("pass 1 (greedy, = the tables)", v1),
                  ("pass 2 (sampled)", v2),
                  ("oracle best-of-2  [label-conditioned]", best)):
        s = stats(v)
        print(f"{nm:44s} " + " ".join(f"{s[h]:8.4f}" for h in hdr))
    only2 = sum(1 for x, y in zip(v1, v2) if _key(x) > 5 >= _key(y))
    lost = sum(1 for x, y in zip(v1, v2) if _key(y) > 5 >= _key(x))
    print(f"\npass 2 newly puts in top-5: {only2} | pass 2 would have lost: {lost}")


if __name__ == "__main__":
    main()
