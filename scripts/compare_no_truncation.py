"""Paired comparison with truncated rows removed.

The `conditional` column in the earlier summaries divided each arm by its own parse rate. That is a
fair correction when failures are format drift, but not when they are *truncation*: the trace runs
past the budget precisely on the rows the model finds hardest, so dropping them leaves each arm
standing on a different, easier subset — and the arm that truncates more gets the bigger discount.

This does the strict version instead. It takes the union of rows truncated in *either* arm, removes
that same set from *both*, and averages what is left. Both arms are then scored on an identical row
set, so the difference is a paired comparison rather than two independently-filtered means.

It also reports how many rows survive, because on some slices the honest answer is that the
comparison no longer rests on enough data to mean anything.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

INTENT_ORDER = {
    "mind": ["personalized", "exploratory", "trending", "zeitgeist"],
    "amazon": ["personalized", "complementary", "trending", "brand_loyalty"],
    "esci": ["exact", "substitute", "complement"],
}


def load(path: Path) -> dict:
    return {(r["i"], r["intent"]): r
            for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def compare(a_path: Path, b_path: Path, intents: list[str]) -> tuple[list, dict]:
    a, b = load(a_path), load(b_path)
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit(f"no shared rows between {a_path} and {b_path}")
    # One drop set for both arms. A row truncated in EITHER arm is removed from BOTH.
    keep = [k for k in keys if not a[k]["truncated"] and not b[k]["truncated"]]
    per = []
    for it in intents:
        ks = [k for k in keys if k[1] == it]
        kk = [k for k in keep if k[1] == it]
        if not ks:
            continue
        row = dict(
            intent=it, n_all=len(ks), n_kept=len(kk),
            a_all=sum(a[k]["ndcg10"] for k in ks) / len(ks),
            b_all=sum(b[k]["ndcg10"] for k in ks) / len(ks),
            a_kept=sum(a[k]["ndcg10"] for k in kk) / len(kk) if kk else float("nan"),
            b_kept=sum(b[k]["ndcg10"] for k in kk) / len(kk) if kk else float("nan"),
            trunc_a=sum(1 for k in ks if a[k]["truncated"]),
            trunc_b=sum(1 for k in ks if b[k]["truncated"]),
        )
        per.append(row)
    agg = dict(
        n_all=len(keys), n_kept=len(keep),
        a_all=sum(r["a_all"] for r in per) / len(per),
        b_all=sum(r["b_all"] for r in per) / len(per),
        a_kept=sum(r["a_kept"] for r in per) / len(per),
        b_kept=sum(r["b_kept"] for r in per) / len(per),
    )
    return per, agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", default="reports/thinking/rows")
    ap.add_argument("--experiment", required=True, choices=["induced", "native"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = Path(args.dump_dir)
    arms = ({"a": "control", "b": "thinking", "an": "control (no thinking)", "bn": "thinking (induced)"}
            if args.experiment == "induced" else
            {"a": "instruct", "b": "thinking", "an": "instruct (no thinking)", "bn": "thinking (native)"})
    prefix = "" if args.experiment == "induced" else "native_"

    title = ("Induced thinking on our trained policies" if args.experiment == "induced"
             else "Native thinker vs instruct, zero-shot")
    out = [f"# Truncation removed — {title}", "",
           "Truncated rows are dropped from **both** arms, using the union of rows truncated in either,",
           "so the two arms are averaged over an identical row set. This is a paired comparison; the",
           "earlier `conditional` column was not, and flattered whichever arm truncated more.", "",
           f"`{arms['an']}` vs `{arms['bn']}`.", "",
           "## MACRO NDCG@10", "",
           "| Dataset | rows kept | " + arms["an"] + " (all) | " + arms["bn"] + " (all) | Δ all | "
           + arms["an"] + " (kept) | " + arms["bn"] + " (kept) | **Δ no-truncation** |",
           "|---|---|---|---|---|---|---|---|"]
    detail = []
    for ds, intents in INTENT_ORDER.items():
        fa = d / f"{prefix}{ds}_{arms['a']}.jsonl"
        fb = d / f"{prefix}{ds}_{arms['b']}.jsonl"
        if not (fa.exists() and fb.exists()):
            out.append(f"| **{ds}** | _pending_ | | | | | | |")
            continue
        per, agg = compare(fa, fb, intents)
        out.append(f"| **{ds}** | {agg['n_kept']}/{agg['n_all']} | {agg['a_all']:.4f} | "
                   f"{agg['b_all']:.4f} | {agg['b_all'] - agg['a_all']:+.4f} | {agg['a_kept']:.4f} | "
                   f"{agg['b_kept']:.4f} | **{agg['b_kept'] - agg['a_kept']:+.4f}** |")
        detail.append(f"\n### {ds}\n")
        detail.append("| intent | rows kept | truncated (A/B) | A all | B all | Δ all | "
                      "A kept | B kept | Δ no-truncation |")
        detail.append("|---|---|---|---|---|---|---|---|---|")
        for r in per:
            detail.append(
                f"| {r['intent']} | {r['n_kept']}/{r['n_all']} | {r['trunc_a']}/{r['trunc_b']} | "
                f"{r['a_all']:.4f} | {r['b_all']:.4f} | {r['b_all'] - r['a_all']:+.4f} | "
                f"{r['a_kept']:.4f} | {r['b_kept']:.4f} | {r['b_kept'] - r['a_kept']:+.4f} |")
    out += ["", "*all* = every row, unparsed scored 0 (the protocol number). *kept* = rows truncated in",
            "neither arm. `rows kept` is the honest denominator: read a Δ only where it is large.",
            ""] + detail + [""]
    Path(args.out).write_text("\n".join(out))
    print("\n".join(out))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
