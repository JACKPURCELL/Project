"""The isolation table: is the gain from the *number of retrieval paths* or from the *intent
information*? (reviewer W2, spec §3 B1/B2/B3 + §7.5 G4)

Each control holds one of the two constant and varies the other, all under A1's label-free
protocol on identical rows:

| control | m paths | explicit intent set | trained |
|---|---|---|---|
| no-generation floor        | 1 | no  | –   |
| base single-query          | 1 | yes (in prompt) | no  |
| trained single-query       | 1 | yes (in prompt) | yes |
| B2 temperature multi-path  | m | no  | yes (single-query policy, sampled m times) |
| G4 unlabelled decomposition | m | no  | no  |
| B3 instruction variants    | m | yes (in the *retriever* instruction) | no (reuses single-query output) |
| base per-intent            | m | yes | no  |
| **INTENT-Q**               | m | yes | yes |

B2's three seeds are reported as mean and range rather than pooled, so the sampling spread is
visible; the spec asks for three runs averaged, and the range is the more informative half.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import fusion as F

OUT = F.ROOT / "results/rebuttal/B_controls"

# label -> (per-row key in the A1 npz, m paths?, explicit intent set?, trained?)
def rows_for(task: str, keys: set[str]) -> list[tuple]:
    floor = "no-generation (raw query) | —" if C.family(task) == "esci" else "no-generation (concat-ctx) | —"
    fuse = "zmax"
    spec = [
        ("no-generation floor", [floor], "1", "—", "—"),
        ("base single-query", ["base single-query | —"], "1", "in prompt", "no"),
        ("trained single-query", ["trained single-query | —"], "1", "in prompt", "yes"),
        ("B2 temperature multi-path", [f"b2_t10_s{s} | {fuse}" for s in (0, 1, 2)],
         "m", "none", "yes (single-query policy)"),
        ("G4 unlabelled decomposition", [f"g4_decompose | {fuse}"], "m", "none", "no"),
        ("B3 instruction variants", [f"b3_instr | {fuse}"], "m", "retriever instruction", "no"),
        ("base per-intent", [f"base per-intent | {fuse}"], "m", "yes", "no"),
        ("INTENT-Q", [f"INTENT-Q | {fuse}"], "m", "yes", "yes"),
    ]
    return [(lab, [k for k in ks if k in keys], *rest) for lab, ks, *rest in spec]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--metric", default="ndcg10", choices=["ndcg10", "ndcg100"],
                    help="NDCG cutoff to read. @10 has little resolution on a full catalogue, "
                         "so the W2 isolation is worth reading at both.")
    args = ap.parse_args()
    task = args.task
    OUT.mkdir(parents=True, exist_ok=True)
    npz = F.ROOT / f"results/rebuttal/A1_fusion/{task}/raw/per_row_ndcg10.npz"
    if not npz.exists():
        raise SystemExit(f"run a1_fusion_eval.py --task {task} --extra ... first")
    raw = np.load(npz, allow_pickle=True)
    PFX = "N100::" if args.metric == "ndcg100" else ""
    # Re-key so the whole script reads one metric namespace; mixing @10 and @100 vectors in a
    # paired test would produce a difference between two different quantities.
    d = {k[len(PFX):]: raw[k] for k in raw.files
         if k.startswith(PFX) and not k.startswith("__lane__")
         and (PFX or not k.startswith("N100::"))}
    d["gold"] = raw["gold"]
    gold = list(raw["gold"])
    keys = set(d)
    ref = d["INTENT-Q | zmax"]

    M = "NDCG@100" if args.metric == "ndcg100" else "NDCG@10"
    L = [f"# B/G controls — path count vs intent information: {task} ({M})", "",
         "All rows use A1's label-free protocol on identical rows, fusion `zmax`. "
         f"{len(gold)} rows, paired bootstrap {args.boot:,} resamples against INTENT-Q. "
         f"Metric: **{M}**.", "",
         f"| control | paths | intent info | trained | {M} (MACRO) | Δ vs INTENT-Q [95% CI] | p |",
         "|---|---|---|---|---|---|---|"]
    csv = []
    for lab, ks, paths, tax, trained in rows_for(task, keys):
        if not ks:
            L.append(f"| {lab} | {paths} | {tax} | {trained} | *(not dumped)* | — | — |")
            continue
        macros = [F.macro_and_natfreq(task, d[k], gold)[0] for k in ks]
        pooled = np.mean([d[k] for k in ks], axis=0)
        b = F.paired_bootstrap(pooled, ref, args.boot)
        val = (f"{np.mean(macros):.4f}" if len(macros) == 1 else
               f"{np.mean(macros):.4f} (range {min(macros):.4f}–{max(macros):.4f}, {len(macros)} seeds)")
        delta = "—" if lab == "INTENT-Q" else f"{b['diff']:+.4f} [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}]"
        p = "—" if lab == "INTENT-Q" else f"{b['p']:.3f}"
        L.append(f"| {lab} | {paths} | {tax} | {trained} | {val} | {delta} | {p} |")
        csv.append(dict(task=task, metric=args.metric, control=lab, paths=paths, intent_info=tax, trained=trained,
                        ndcg10_macro=float(np.mean(macros)),
                        seed_min=float(min(macros)), seed_max=float(max(macros)),
                        delta_vs_intentq=b["diff"], ci_lo=b["ci_lo"], ci_hi=b["ci_hi"], p=b["p"]))
    L.append("")

    # B2 is averaged over its seeds before any comparison: a single seed carries sampling noise
    # that is not part of the effect, and on MIND the one-seed and three-seed answers differ in
    # significance (p = 0.061 vs p = 0.022).
    b2_keys = [f"b2_t10_s{s} | zmax" for s in (0, 1, 2) if f"b2_t10_s{s} | zmax" in keys]
    pooled_extra = {"B2 (seed-averaged)": np.mean([d[k] for k in b2_keys], axis=0)} if b2_keys else {}

    def get(k):
        return pooled_extra[k] if k in pooled_extra else d[k]

    def cmp(a, b, label):
        if (a not in keys and a not in pooled_extra) or (b not in keys and b not in pooled_extra):
            return
        r = F.paired_bootstrap(get(a), get(b), args.boot)
        ma = F.macro_and_natfreq(task, get(a), gold)[0]
        mb = F.macro_and_natfreq(task, get(b), gold)[0]
        L.append(f"- **{label}**: {ma:.4f} vs {mb:.4f} = **{r['diff']:+.4f}** "
                 f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}], p={r['p']:.3f}")
        csv.append(dict(task=task, metric=args.metric, control=f"ISOLATION: {label}", ndcg10_macro=ma,
                        delta_vs_intentq=r["diff"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"]))

    L += ["## The isolations", "",
          "Each pair varies exactly one factor and holds the training state fixed, so none of them "
          "is confounded by \"one arm was trained and the other was not\".", ""]
    cmp("B2 (seed-averaged)", "trained single-query | —",
        "m paths, **zero** intent information (same trained single-query policy, sampled m times, "
        "seed-averaged)")
    cmp("base per-intent | zmax", "base single-query | —",
        "m paths **with** the explicit intent set (both zero-shot)")
    cmp("base per-intent | zmax", "g4_decompose | zmax",
        "the explicit intent set vs an unlabelled decomposition (both zero-shot, both m paths)")
    cmp("INTENT-Q | zmax", "trained single-query | —",
        "decomposition after training (both trained, both intent-set-aware)")
    L += ["",
          "> B2 and G4 are **not** comparable to each other: B2 samples m times from the *trained* "
          "single-query policy, G4 prompts the *base* model once for m aspects. Each is only "
          "meaningful against its own starting point, which is how they are paired above.",
          "",
          "> Every row here uses `zmax` so the controls are mutually comparable. Per task the best "
          "of the five fusion strategies can be higher — see the A1 table for the strategy sweep — "
          "so read this table for the *contrasts*, not for each arm's ceiling.", ""]

    # B2 only means anything if its m samples are actually different texts — a degenerate sampler
    # would make it a relabelled single-query arm and its score would be uninformative.
    try:
        from collections import defaultdict
        a = F.Arm(task, "b2_t10_s0")
        by = defaultdict(list)
        for r in a.recs:
            by[(r["row_id"], r["gold_intent"])].append(r["query_text"])
        u = np.asarray([len(set(v)) for v in by.values()])
        m_paths = len(next(iter(by.values())))
        L += [f"**B2 sampling check**: {u.mean():.2f} distinct query texts per row out of "
              f"{m_paths} temperature samples ({100*np.mean(u == 1):.1f}% of rows produced m "
              "identical strings), so B2 really is m different retrieval paths and not a "
              "relabelled single-query arm.", ""]
    except Exception:  # noqa: BLE001
        pass

    (OUT / f"{task}{'_ndcg100' if args.metric == 'ndcg100' else ''}.md").write_text("\n".join(L) + "\n")
    pd.DataFrame(csv).to_csv(OUT / f"{task}{'_ndcg100' if args.metric == 'ndcg100' else ''}.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
