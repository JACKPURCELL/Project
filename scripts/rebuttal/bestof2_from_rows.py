"""best-of-2 over two generation passes of `category_fusion_eval.py`, joined on its row key.

The greedy pass is the one behind the published tables; the second pass is the same rows, same
checkpoint, same fusion strategy, generated at temperature. For each purchase the better of the two
fused ranks is kept.

Keeping the better rank requires knowing which pass was right, so this is an oracle ceiling on what a
second sample could buy, not a servable protocol. It is labelled that way in the output and belongs
next to the greedy number, never in place of it in a method-results column.
"""
from __future__ import annotations

import argparse
import math

import pandas as pd

MISS = 10 ** 9


def stats(ranks, ks=(5, 10, 100)):
    r = [x if x else MISS for x in ranks]
    o = {}
    for k in ks:
        o[f"R@{k}"] = sum(x <= k for x in r) / len(r)
        o[f"N@{k}"] = sum(1 / math.log2(x + 1) if x <= k else 0.0 for x in r) / len(r)
    o["MRR"] = sum(1.0 / x for x in r) / len(r)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass1", required=True, help="rows parquet of the greedy pass")
    ap.add_argument("--pass2", required=True, help="rows parquet of the sampled pass")
    ap.add_argument("--fusion", default="zmax", help="the strategy the tables fix, score-norm")
    ap.add_argument("--name", default="")
    a = ap.parse_args()

    col = f"rank_fused_{a.fusion}"
    d1 = pd.read_parquet(a.pass1)[["key", col]].rename(columns={col: "r1"})
    d2 = pd.read_parquet(a.pass2)[["key", col]].rename(columns={col: "r2"})
    d = d1.merge(d2, on="key", how="inner")
    if len(d) != len(d1) or len(d) != len(d2):
        print(f"!! joined {len(d):,} of {len(d1):,} / {len(d2):,} rows - the two passes did not "
              f"sample the same purchases")
    v1, v2 = d["r1"].tolist(), d["r2"].tolist()
    best = [min(x or MISS, y or MISS) for x, y in zip(v1, v2)]

    print(f"\n{a.name or a.pass1}  fusion={a.fusion}  n={len(d):,}")
    hdr = ["R@5", "N@5", "R@10", "N@10", "R@100", "N@100", "MRR"]
    print(f"{'arm':44s} " + " ".join(f"{h:>8s}" for h in hdr))
    for nm, v in (("pass 1 (greedy, = the tables)", v1),
                  ("pass 2 (sampled)", v2),
                  ("oracle best-of-2  [label-conditioned]", best)):
        s = stats(v)
        print(f"{nm:44s} " + " ".join(f"{s[h]:8.4f}" for h in hdr))
    gain = sum(1 for x, y in zip(v1, v2) if (x or MISS) > 5 >= (y or MISS))
    lost = sum(1 for x, y in zip(v1, v2) if (y or MISS) > 5 >= (x or MISS))
    print(f"pass 2 newly puts in top-5: {gain} | pass 2 would have lost: {lost}")


if __name__ == "__main__":
    main()
