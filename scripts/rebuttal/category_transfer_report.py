"""Cross-category table: base vs Beauty-transferred vs category-trained, with paired bootstrap.

Three questions, in the order they matter:

1. does decomposition beat a single query on a category the paper never used?
2. does a policy trained on Beauty carry to that category with **no retraining**?
3. how much does training on the category itself add over that transfer?

(3) is the one that decides the deployment story: if per-category training barely beats transfer,
one policy covers many categories and "you must retrain per domain" stops being a valid objection.

Arms are paired on (user, target) so the bootstrap resamples rows, not arms.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
RES = ROOT / "results/rebuttal"
# Not a fixed list: Yelp replaces `brand_loyalty` with `locality` because it has no brand field,
# so the intent names are read from whatever the arms actually scored. Hardcoding them printed an
# all-nan brand_loyalty column and silently dropped locality.
DEFAULT_INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]
ORDER = ["base_single", "base_perintent", "beautytrained_single", "beautytrained_perintent",
         "cattrained_single", "cattrained_perintent",
         "jointtrained_single", "jointtrained_perintent"]
PRETTY = {
    "base_single": "base 4B, single query",
    "base_perintent": "base 4B, per-intent",
    "beautytrained_single": "Beauty-trained, single query",
    "beautytrained_perintent": "**Beauty-trained, per-intent (transfer)**",
    "cattrained_single": "category-trained, single query",
    "cattrained_perintent": "**category-trained, per-intent**",
    "jointtrained_single": "joint-trained (3 categories), single query",
    "jointtrained_perintent": "**joint-trained (3 categories), per-intent**",
}

# Each category's trained arms were written under its own label; read them under one name so the
# table and the comparison list stay identical across categories.
ALIAS = {f"{p}trained_{a}": f"cattrained_{a}"
         for p in ("vg", "cl", "sp", "st") for a in ("single", "perintent")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or RES / f"CATEGORY_TRANSFER_{a.prefix}.md"

    agg, rows = {}, {}
    for lab in list(ORDER) + list(ALIAS):
        j = RES / f"transfer_{a.prefix}__{lab}.json"
        p = RES / f"transfer_{a.prefix}__{lab}_rows.parquet"
        canon = ALIAS.get(lab, lab)
        if j.exists():
            agg[canon] = json.loads(j.read_text())
        if p.exists():
            rows[canon] = pd.read_parquet(p)
    if not agg:
        raise SystemExit("no results found")

    seen: list[str] = []
    for d in agg.values():
        for k in d.get("per_intent", {}):
            if k != "single" and k not in seen:
                seen.append(k)
    INTENTS = seen or DEFAULT_INTENTS

    L: list[str] = []
    W = L.append
    W(f"# Cross-category generalisation — {a.prefix}\n")
    W("Macro NDCG@10 over the four intents, oracle routing (the paper's main-table protocol). "
      "The pipeline is Beauty's, parameterised by category: same benchmark variant "
      "(`5core/timestamp`, matched by row count), same intent rules and thresholds, same document "
      "truncation, same balanced training size.\n")

    W("\n| arm | macro@10 | " + " | ".join(INTENTS) + " |")
    W("|---|---|" + "---|" * len(INTENTS))
    for lab in ORDER:
        d = agg.get(lab)
        if not d:
            continue
        pi = d["per_intent"]
        cells = [f"{pi.get(i, pi.get('single', float('nan'))):.4f}" for i in INTENTS]
        W(f"| {PRETTY[lab]} | {d['macro_ndcg10']:.4f} | " + " | ".join(cells) + " |")

    def boot(x: str, y: str):
        if x not in rows or y not in rows:
            return None
        A = rows[x].groupby("key")["ndcg10"].mean()
        B = rows[y].groupby("key")["ndcg10"].mean()
        common = A.index.intersection(B.index)
        if len(common) < 50:
            return None
        d = (A.loc[common] - B.loc[common]).to_numpy()
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(d), size=(10000, len(d)))
        bs = d[idx].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return d.mean(), lo, hi, 2 * min((bs <= 0).mean(), (bs >= 0).mean()), len(common)

    pairs = [("base_perintent", "base_single", "decomposition, base model"),
             ("beautytrained_perintent", "beautytrained_single", "decomposition, Beauty-trained"),
             ("cattrained_perintent", "cattrained_single", "decomposition, category-trained"),
             ("beautytrained_perintent", "base_perintent", "transfer of training (no retraining)"),
             ("cattrained_perintent", "beautytrained_perintent",
              "category training over transfer"),
             ("jointtrained_perintent", "jointtrained_single",
              "decomposition, joint-trained"),
             ("jointtrained_perintent", "cattrained_perintent",
              "joint training vs training on this category"),
             ("jointtrained_perintent", "beautytrained_perintent",
              "joint training vs Beauty-only transfer")]
    W("\n## Paired bootstrap (10,000 resamples over rows shared by both arms)\n")
    W("| comparison | Δ macro@10 | 95% CI | p | n rows |")
    W("|---|---|---|---|---|")
    for x, y, name in pairs:
        r = boot(x, y)
        if r is None:
            W(f"| {name} | _per-row values not available_ | — | — | — |")
            continue
        m, lo, hi, pv, n = r
        W(f"| {name} | {m:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {pv:.4f} | {n:,} |")

    W("\nNote on absolute values: this category's catalogue and intent mix differ from Beauty's, so "
      "scores are not comparable *across* categories — only the within-category arm differences "
      "are.\n")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
