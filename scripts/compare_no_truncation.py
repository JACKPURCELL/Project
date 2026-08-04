"""Paired comparison with failed rows removed from both arms.

The `conditional` column in the earlier summaries divided each arm by its own parse rate. That is not
a paired comparison: each arm ends up averaged over a *different* subset, and whichever arm fails
more gets the bigger discount, which flatters it.

This removes the same rows from both arms and averages what is left, so the difference is paired.

  --filter unparsed  (default) drop rows where either arm produced no usable JSON query. This is the
                     "did the query itself get worse" question, with generation failures — bad
                     format, truncation, refusals, anything — taken off the table entirely.
  --filter truncated drop only rows where either arm hit the token cap. Keeps genuine format
                     failures in, scored 0, since a policy that emits unparseable output has failed.

Both are reported against the unfiltered protocol number, and the surviving row count is printed,
because on some slices the honest answer is that too little is left to conclude anything.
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


def compare(a_path: Path, b_path: Path, intents: list[str], mode: str) -> tuple[list, dict]:
    a, b = load(a_path), load(b_path)
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit(f"no shared rows between {a_path} and {b_path}")
    # One drop set for both arms: a row that failed in EITHER arm is removed from BOTH.
    failed = ((lambda r: not r["parsed"]) if mode == "unparsed"
              else (lambda r: r["truncated"]))
    keep = [k for k in keys if not failed(a[k]) and not failed(b[k])]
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
            fail_a=sum(1 for k in ks if failed(a[k])),
            fail_b=sum(1 for k in ks if failed(b[k])),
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
    ap.add_argument("--filter", choices=["unparsed", "truncated"], default="unparsed",
                    help="which rows to drop from BOTH arms")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = Path(args.dump_dir)
    arms = ({"a": "control", "b": "thinking", "an": "control (no thinking)", "bn": "thinking (induced)"}
            if args.experiment == "induced" else
            {"a": "instruct", "b": "thinking", "an": "instruct (no thinking)", "bn": "thinking (native)"})
    prefix = "" if args.experiment == "induced" else "native_"

    title = ("Induced thinking on our trained policies" if args.experiment == "induced"
             else "Native thinker vs instruct, zero-shot")
    what = ("rows where either arm produced no usable JSON query"
            if args.filter == "unparsed" else "rows where either arm hit the token cap")
    label = "No-JSON rows dropped" if args.filter == "unparsed" else "Truncated rows dropped"
    out = [f"# {label} — {title}", "",
           f"Dropped from **both** arms: {what}. The same rows are removed on both sides, so the two",
           "means rest on an identical row set and the difference is paired. The earlier `conditional`",
           "column was not paired — it divided each arm by its own parse rate, which discounts whichever",
           "arm failed more and flatters it.", "",
           f"`{arms['an']}` vs `{arms['bn']}`.", "",
           "## MACRO NDCG@10", "",
           "| Dataset | rows kept | " + arms["an"] + " (all) | " + arms["bn"] + " (all) | Δ all | "
           + arms["an"] + " (kept) | " + arms["bn"] + " (kept) | **Δ filtered** |",
           "|---|---|---|---|---|---|---|---|"]
    detail = []
    for ds, intents in INTENT_ORDER.items():
        fa = d / f"{prefix}{ds}_{arms['a']}.jsonl"
        fb = d / f"{prefix}{ds}_{arms['b']}.jsonl"
        if not (fa.exists() and fb.exists()):
            out.append(f"| **{ds}** | _pending_ | | | | | | |")
            continue
        per, agg = compare(fa, fb, intents, args.filter)
        out.append(f"| **{ds}** | {agg['n_kept']}/{agg['n_all']} | {agg['a_all']:.4f} | "
                   f"{agg['b_all']:.4f} | {agg['b_all'] - agg['a_all']:+.4f} | {agg['a_kept']:.4f} | "
                   f"{agg['b_kept']:.4f} | **{agg['b_kept'] - agg['a_kept']:+.4f}** |")
        detail.append(f"\n### {ds}\n")
        detail.append("| intent | rows kept | failed (A/B) | A all | B all | Δ all | "
                      "A kept | B kept | Δ filtered |")
        detail.append("|---|---|---|---|---|---|---|---|---|")
        for r in per:
            detail.append(
                f"| {r['intent']} | {r['n_kept']}/{r['n_all']} | {r['fail_a']}/{r['fail_b']} | "
                f"{r['a_all']:.4f} | {r['b_all']:.4f} | {r['b_all'] - r['a_all']:+.4f} | "
                f"{r['a_kept']:.4f} | {r['b_kept']:.4f} | {r['b_kept'] - r['a_kept']:+.4f} |")
    out += ["", "*all* = every row, failures scored 0 (the protocol number). *kept* = rows that",
            "succeeded in both arms. `rows kept` is the honest denominator: where it collapses, the Δ",
            "next to it is a survivor-biased sample of the easy rows, not a measurement.",
            ""] + detail + [""]
    Path(args.out).write_text("\n".join(out))
    print("\n".join(out))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
