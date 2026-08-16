"""A1 — end-to-end evaluation that never reads an intent label.

The published MACRO uses the ground-truth intent to choose which lane to score. On Beauty and MIND
that label is itself a function of the target item's attributes, so the reported number is an
*oracle-routed* one. This script measures what the same policy delivers when nothing routes it.

Two tables, because the label is used in two different ways and they are not on the same scale:

  Table A  the published protocol — the label picks the lane *and* narrows which positives count.
  Table B  no label anywhere — every lane is generated, the lists are fused, and the result is
           scored against what was actually observed.

Only within Table B is a subtraction meaningful: its last row keeps the label for routing alone,
against the same targets as every other row, so `routing oracle − best fusion` is a like-for-like
gap. Beauty has one target per sample, so there the label narrows nothing and Table A's number and
Table B's routing-oracle row are the same measurement. On MIND and ESCI they are not, and the
published column is reported beside Table B rather than subtracted from it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import fusion as F

OUT = F.ROOT / "results/rebuttal/A1_fusion"

# NDCG@100 is reported alongside NDCG@10 on every task. On the full-catalogue tasks @10 has
# almost no resolution — 93% of Beauty targets and 46% of ESCI targets start outside the top ten —
# so a method change can move the ranking a long way without touching @10 at all.
METRICS = ["ndcg10", "ndcg100", "recall10", "recall100", "mrr", "hr10"]

# arm label -> (dump name, kind). `kind` decides how the lanes are combined.
ARMS = {
    "amazon": [
        ("no-generation (concat-ctx)", "concat", "single"),
        ("base per-intent", "base_perintent", "fuse"),
        ("base single-query", "base_single", "single"),
        ("trained single-query", "single_trained", "single"),
        ("INTENT-Q", "intentq", "fuse"),
    ],
    "mind": [
        ("no-generation (concat-ctx)", "concat", "single"),
        ("base per-intent", "base_perintent", "fuse"),
        ("base single-query", "base_single", "single"),
        ("trained single-query", "single_trained", "single"),
        ("INTENT-Q", "intentq", "fuse"),
    ],
    "esci": [
        ("no-generation (raw query)", "raw", "single"),
        ("base per-intent", "base_perintent", "fuse"),
        ("base single-query", "base_single", "single"),
        ("trained single-query", "single_trained", "single"),
        ("INTENT-Q", "intentq", "fuse"),
    ],
}


def score_arm(arm: F.Arm, how: str | None, rows: list[tuple[str, str]],
              oracle: str = "") -> dict[str, np.ndarray]:
    """Per-row metrics for one arm under one fusion strategy.

    `oracle=""`     no label is read: fuse every lane, score against the observed targets.
    `oracle="route"` read the label to pick the lane, still score against the observed targets.
    `oracle="full"`  read the label to pick the lane AND to narrow the targets — the published
                     protocol.
    """
    task = arm.task
    K = 1000 if not arm.pool_task else 4096
    out = {m: np.zeros(len(rows)) for m in METRICS}
    lane_src = np.full(len(rows), -1, dtype=object)
    for i, (rid, gold) in enumerate(rows):
        lanes = arm.by_row.get((rid, gold))
        if not lanes:
            continue
        if oracle:
            n = lanes.get(gold, lanes.get("single"))
            if n is None:
                continue
            lists = [arm.ranked(n, K)]
            tids = arm.recs[n]["target_ids"] if oracle == "full" else F.observed_targets(arm, rid)
        else:
            lists = [arm.ranked(n, K) for _, n in sorted(lanes.items())]
            tids = F.observed_targets(arm, rid)
        keys = arm.target_keys(0, list(tids))
        if not keys:
            continue
        fused = F.fuse(lists, how or "rrf60", K) if len(lists) > 1 else (
            lists[0][0][:K] if len(lists[0][0]) else np.zeros(0))
        fallback = arm.recs[next(iter(lanes.values()))]["catalog_size"] + 1
        r = F.ranks_in(np.asarray(fused), keys, fallback)
        m = C.metrics_from_ranks(r, len(keys))
        for k in METRICS:
            out[k][i] = m[k]
        # which lane put the best-ranked hit into the fused list (diagnostic, oracle-free)
        if not oracle and len(lists) > 1:
            best, bl = 10**9, -1
            for (lane, n), (ids, _) in zip(sorted(lanes.items()), lists):
                pos = {x: p for p, x in enumerate(ids.tolist(), 1)}
                v = min([pos.get(t, 10**9) for t in keys] or [10**9])
                if v < best:
                    best, bl = v, lane
            lane_src[i] = bl
    out["_lane"] = lane_src
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--extra", default="",
                    help="comma-separated extra dump names to score as arms "
                         "(B2/B3/G4/B5 controls); lanes>1 are fused")
    args = ap.parse_args()
    task = args.task
    outdir = OUT / task
    (outdir / "raw").mkdir(parents=True, exist_ok=True)

    arm_spec = list(ARMS[C.family(task)])
    for name in [x.strip() for x in args.extra.split(",") if x.strip()]:
        arm_spec.append((name, name, "fuse"))
    arms: dict[str, F.Arm] = {}
    for label, name, kind in arm_spec:
        if (F.RAW / f"{task}__{name}.jsonl").exists():
            arms[name] = F.Arm(task, name)
    if "intentq" not in arms:
        raise SystemExit(f"no INTENT-Q dump for {task} yet")

    rows = arms["intentq"].rows
    gold = [g for _, g in rows]
    print(f"{task}: {len(rows)} (sample, gold_intent) rows; arms {list(arms)}")

    # every arm must cover the same rows, or the pairing is a lie
    for n, a in arms.items():
        missing = sum(1 for r in rows if r not in a.by_row)
        if missing:
            print(f"  WARNING {n}: {missing}/{len(rows)} rows missing")

    table = []          # Table B: no-oracle protocol
    pub_table = []      # Table A: the published protocol (oracle routing + gold targets)
    per_row_store: dict[str, np.ndarray] = {}
    pub_store: dict[str, np.ndarray] = {}

    def add(store: list, prow: dict, label: str, fusion: str, res: dict):
        rec = dict(task=task, arm=label, fusion=fusion, n=len(rows))
        for m in METRICS:
            macro, nat = F.macro_and_natfreq(task, res[m], gold)
            rec[f"{m}_macro"] = macro
            rec[f"{m}_natfreq"] = nat
        mu, lo, hi = F.mean_ci(res["ndcg10"], args.boot)
        rec["ndcg10_pooled"], rec["ndcg10_ci_lo"], rec["ndcg10_ci_hi"] = mu, lo, hi
        store.append(rec)
        prow[f"{label} | {fusion}"] = res["ndcg10"]
        prow[f"N100::{label} | {fusion}"] = res["ndcg100"]
        if isinstance(res.get("_lane"), np.ndarray):
            prow[f"__lane__{label} | {fusion}"] = res["_lane"]

    # ---------- Table A: the published protocol, every arm, both averaging conventions ----
    # Controls whose lanes are not the intent taxonomy (B2's `t0..`, G4's `f0..`, temperature
    # paths) have no gold lane to route to, so they simply do not have a Table A row.
    for label, name, kind in arm_spec:
        a = arms.get(name)
        if a is None:
            continue
        if not ({"single"} | set(C.TASKS[task]["intents"])) & set(a.lanes):
            continue
        add(pub_table, pub_store, label, "oracle-full", score_arm(a, None, rows, "full"))

    # Cross-check: Table A re-derives the oracle-routed macro by *fusing* (a one-lane fuse) and
    # then ranking the targets in the fused list, while `dump_artifacts` computed the same
    # quantity directly from `target_global_ranks`. Two independent paths to one number — they
    # must agree. They did not, once: MIND stores `pool_ranked = candidate_items` for a lane that
    # failed to parse, and feeding that unordered list to the fusion let it score above chance.
    for label, name, kind in arm_spec:
        a = arms.get(name)
        if a is None or not ({"single"} | set(C.TASKS[task]["intents"])) & set(a.lanes):
            continue
        direct = {}
        for (rid, g), lanes in a.by_row.items():
            n = lanes.get(g, lanes.get("single"))
            if n is None or a.recs[n]["n_target_in_catalog"] == 0:
                continue
            rec = a.recs[n]
            direct.setdefault(g, []).append(C.metrics_from_ranks(
                np.asarray(rec["target_global_ranks"]), len(rec["target_ids"]))["ndcg10"])
        if not direct:
            continue
        dm = float(np.mean([np.mean(v) for v in direct.values()]))
        tm = next(r["ndcg10_macro"] for r in pub_table if r["arm"] == label)
        if abs(dm - tm) > 0.002:
            print(f"  CROSS-CHECK FAILED {name}: table {tm:.4f} vs target-rank {dm:.4f}")

    # ---------- Table B: no labels anywhere ---------------------------------------------
    for label, name, kind in arm_spec:
        if name not in arms:
            continue
        a = arms[name]
        if kind == "fuse" and len(a.lanes) > 1:
            for how in F.FUSIONS:
                add(table, per_row_store, label, how, score_arm(a, how, rows))
        else:
            add(table, per_row_store, label, "—", score_arm(a, None, rows))
    # the routing oracle, scored on the SAME targets as everything else in Table B
    add(table, per_row_store, "INTENT-Q + ORACLE routing", "oracle-route",
        score_arm(arms["intentq"], None, rows, "route"))

    pd.DataFrame(table).to_csv(outdir / "table.csv", index=False)
    pd.DataFrame(pub_table).to_csv(outdir / "table_published_protocol.csv", index=False)

    # ---- significance ----------------------------------------------------------------
    def boots_vs(store: dict, ref_key: str, prefix: str = "") -> dict:
        """Paired bootstraps against one reference arm, within a single metric.

        `prefix` selects the metric namespace ("" = NDCG@10, "N100::" = NDCG@100). Mixing them
        would pair an @100 vector against an @10 reference and produce a number that means nothing.
        """
        out = {}
        ref = store.get(prefix + ref_key)
        if ref is None:
            return out
        for k, v in store.items():
            if k.startswith("__lane__") or k == prefix + ref_key:
                continue
            if (k.startswith("N100::")) != bool(prefix):
                continue
            out[k[len(prefix):]] = F.paired_bootstrap(v, ref, args.boot)
        return out

    floor_label = ARMS[C.family(task)][0][0]
    boots = boots_vs(per_row_store, "trained single-query | —")
    boots_floor = boots_vs(per_row_store, f"{floor_label} | —")
    pub_boots = boots_vs(pub_store, "trained single-query | oracle-full")
    pub_boots_floor = boots_vs(pub_store, f"{floor_label} | oracle-full")
    boots100 = boots_vs(per_row_store, "trained single-query | —", "N100::")
    boots100_floor = boots_vs(per_row_store, f"{floor_label} | —", "N100::")
    pub_boots100 = boots_vs(pub_store, "trained single-query | oracle-full", "N100::")
    with (outdir / "bootstrap.json").open("w") as f:
        json.dump(dict(no_oracle_vs_single=boots, no_oracle_vs_floor=boots_floor,
                       published_protocol_vs_single=pub_boots,
                       published_protocol_vs_floor=pub_boots_floor,
                       ndcg100_no_oracle_vs_single=boots100,
                       ndcg100_no_oracle_vs_floor=boots100_floor,
                       ndcg100_published_vs_single=pub_boots100), f, indent=1)

    # ---- markdown -------------------------------------------------------------------
    tgt = ("the held-out purchase" if C.family(task) == "amazon" else
           "the union of the query's E/S/C positives" if C.family(task) == "esci" else
           "every article actually clicked in the impression")
    L = [f"# A1 / A2 / A3 — {task}", "",
         f"- {len(rows)} (sample, gold-intent) rows: the published protocol's own sample, "
         f"reproduced from `np.random.default_rng(42)`.",
         f"- 95% CIs and p values: paired bootstrap over rows, {args.boot:,} resamples. "
         "Greedy decoding throughout.", "",
         "## Table A — the published protocol (ORACLE routing + gold target subset)", "",
         "This is the paper's own table, with the second averaging convention (A2) and CIs (A3) "
         "added. Every row reads the ground-truth intent label twice: to pick which lane to score, "
         "and to decide which positives count.", "",
         "| Arm | NDCG@10 (MACRO) | 95% CI | **NDCG@100 (MACRO)** | Nat.-freq wtd (N@10) | "
         f"Recall@10 | Recall@100 | Δ vs single-query (N@10) | p | Δ vs {floor_label} | p |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in pub_table:
        b = pub_boots.get(f"{r['arm']} | oracle-full")
        bf = pub_boots_floor.get(f"{r['arm']} | oracle-full")
        d = f"{b['diff']:+.4f} [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}]" if b else "—"
        pv = f"{b['p']:.3f}" if b else "—"
        d2 = f"{bf['diff']:+.4f} [{bf['ci_lo']:+.4f}, {bf['ci_hi']:+.4f}]" if bf else "—"
        pv2 = f"{bf['p']:.3f}" if bf else "—"
        L.append(f"| {r['arm']} | {r['ndcg10_macro']:.4f} | "
                 f"[{r['ndcg10_ci_lo']:.4f}, {r['ndcg10_ci_hi']:.4f}] | **{r['ndcg100_macro']:.4f}** | "
                 f"{r['ndcg10_natfreq']:.4f} | "
                 f"{r['recall10_macro']:.4f} | {r['recall100_macro']:.4f} | {d} | {pv} | {d2} | {pv2} |")
    L += ["", "> The CI here is over the *pooled* per-row NDCG@10, not over the macro; the macro "
              "column is the mean of the per-intent means, as published.", "",
          "### B4 — the per-intent column, filled in for the single-query arms too", "",
          "The published Beauty table leaves every single-query arm's per-intent cell as `n/a`. "
          "There is nothing to compute differently: a single-query arm returns one ranked list, "
          "and that list is scored separately on each intent's test subset — exactly what the MIND "
          "table already does. Filled in below for every arm and every task.", "",
          "| Arm | " + " | ".join(C.TASKS[task]["intents"]) + " | MACRO |",
          "|---" * (len(C.TASKS[task]["intents"]) + 2) + "|"]
    for r in pub_table:
        v = pub_store[f"{r['arm']} | oracle-full"]
        cells = []
        for it in C.TASKS[task]["intents"]:
            m = np.asarray(gold) == it
            cells.append(f"{v[m].mean():.4f}" if m.any() else "—")
        L.append(f"| {r['arm']} | " + " | ".join(cells) + f" | {r['ndcg10_macro']:.4f} |")
    L += ["", "Same table at **NDCG@100**, where a full catalogue actually has resolution:", "",
          "| Arm | " + " | ".join(C.TASKS[task]["intents"]) + " | MACRO |",
          "|---" * (len(C.TASKS[task]["intents"]) + 2) + "|"]
    for r in pub_table:
        v = pub_store[f"N100::{r['arm']} | oracle-full"]
        cells = []
        for it in C.TASKS[task]["intents"]:
            m = np.asarray(gold) == it
            cells.append(f"{v[m].mean():.4f}" if m.any() else "—")
        L.append(f"| {r['arm']} | " + " | ".join(cells) + f" | {r['ndcg100_macro']:.4f} |")
    L += ["",
          "## Table B — A1: no intent label is read anywhere", "",
          f"Every lane is generated for every sample, the m lists are fused, and the result is "
          f"scored against {tgt}. The last row keeps the gold label for routing only — its targets "
          "are the same as every other row here, so it *is* comparable, unlike Table A.", "",
          "| Arm | Fusion | NDCG@10 (MACRO) | **NDCG@100 (MACRO)** | Nat.-freq wtd (N@10) | "
          "Recall@10 | Recall@100 | MRR | HR@10 | "
          f"Δ vs single-query (N@10) [95% CI] | p | Δ vs {floor_label} | p |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        k = f"{r['arm']} | {r['fusion']}"
        b, bf = boots.get(k), boots_floor.get(k)
        d = f"{b['diff']:+.4f} [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}]" if b else "—"
        pv = f"{b['p']:.3f}" if b else "—"
        df_ = f"{bf['diff']:+.4f}" if bf else "—"
        pvf = f"{bf['p']:.3f}" if bf else "—"
        L.append(f"| {r['arm']} | {r['fusion']} | {r['ndcg10_macro']:.4f} | "
                 f"**{r['ndcg100_macro']:.4f}** | {r['ndcg10_natfreq']:.4f} | "
                 f"{r['recall10_macro']:.4f} | {r['recall100_macro']:.4f} | {r['mrr_macro']:.4f} | "
                 f"{r['hr10_macro']:.4f} | {d} | {pv} | {df_} | {pvf} |")
    L.append("")

    # ---- the oracle gap --------------------------------------------------------------
    best = max((r for r in table if r["arm"] == "INTENT-Q"), key=lambda r: r["ndcg10_macro"])
    o_route = next(r for r in table if r["fusion"] == "oracle-route")
    pub_iq = next(r for r in pub_table if r["arm"] == "INTENT-Q")
    same_targets = C.family(task) == "amazon"
    L += ["## How much of the published number comes from the oracle", "",
          "| | NDCG@10 (MACRO) |", "|---|---|",
          f"| INTENT-Q + best fusion (`{best['fusion']}`), no labels | {best['ndcg10_macro']:.4f} |",
          f"| INTENT-Q + ORACLE routing, same targets | {o_route['ndcg10_macro']:.4f} |",
          f"| **routing-oracle gap** | **{o_route['ndcg10_macro']-best['ndcg10_macro']:+.4f}** |",
          f"| INTENT-Q, published protocol (routing + gold targets) | {pub_iq['ndcg10_macro']:.4f} |", ""]
    br = F.paired_bootstrap(per_row_store["INTENT-Q + ORACLE routing | oracle-route"],
                            per_row_store[f"INTENT-Q | {best['fusion']}"], args.boot)
    br100 = F.paired_bootstrap(per_row_store["N100::INTENT-Q + ORACLE routing | oracle-route"],
                               per_row_store[f"N100::INTENT-Q | {best['fusion']}"], args.boot)
    L += [f"Routing-oracle gap, paired: **{br['diff']:+.4f}** [{br['ci_lo']:+.4f}, "
          f"{br['ci_hi']:+.4f}], p={br['p']:.3f} on NDCG@10; "
          f"**{br100['diff']:+.4f}** [{br100['ci_lo']:+.4f}, {br100['ci_hi']:+.4f}], "
          f"p={br100['p']:.3f} on NDCG@100.", "",
          "| | NDCG@10 | NDCG@100 |", "|---|---|---|",
          f"| INTENT-Q + best fusion (`{best['fusion']}`) | {best['ndcg10_macro']:.4f} | "
          f"{best['ndcg100_macro']:.4f} |",
          f"| INTENT-Q + ORACLE routing | {o_route['ndcg10_macro']:.4f} | "
          f"{o_route['ndcg100_macro']:.4f} |",
          f"| INTENT-Q, published protocol | {pub_iq['ndcg10_macro']:.4f} | "
          f"{pub_iq['ndcg100_macro']:.4f} |", ""]
    if same_targets:
        L += ["Beauty has one target per sample, so the gold label narrows nothing and the "
              "published number and the routing-oracle row are the *same* measurement. The whole "
              "oracle content of the published MACRO is therefore the routing gap above.", ""]
    else:
        L += ["> **Not a subtraction.** On this task the gold label also picks *which positives "
              "count*, so the published number is computed against a different (smaller) target "
              "set and is not on the same scale as the rows above. Only the routing gap is a "
              "like-for-like difference; the published column is reported beside it, not "
              "subtracted from it.", ""]
    b = boots.get(f"INTENT-Q | {best['fusion']}")
    if b:
        L += [f"INTENT-Q + `{best['fusion']}` vs trained single-query, no labels either side: "
              f"**{b['diff']:+.4f}** [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}], p={b['p']:.3f}, "
              f"{b['up']} up / {b['down']} down / {b['tied']} tied of {b['n']}.", ""]
    bf = boots_floor.get(f"INTENT-Q | {best['fusion']}")
    if bf:
        L += [f"INTENT-Q + `{best['fusion']}` vs the no-generation floor: "
              f"**{bf['diff']:+.4f}** [{bf['ci_lo']:+.4f}, {bf['ci_hi']:+.4f}], p={bf['p']:.3f}, "
              f"{bf['up']} up / {bf['down']} down / {bf['tied']} tied.", ""]

    # ---- lane contribution (diagnostic, uses gold_intent — ORACLE, reporting only) ----
    lane_key = f"__lane__INTENT-Q | {best['fusion']}"
    if lane_key in per_row_store:
        lanes = per_row_store[lane_key]
        L += ["## Which lane supplies the best hit (diagnostic)", "",
              "`# ORACLE — diagnostic only`: the *rows* are grouped by gold intent. The fusion "
              "itself never saw a label.", ""]
        if C.family(task) == "esci":
            L += ["> On ESCI every query appears in all three strata with the same fused list and "
                  "the same union target set, so the three rows are identical by construction — "
                  "read any one of them as the per-query distribution.", ""]
        L += [
              "| gold intent | " + " | ".join(C.TASKS[task]["intents"]) + " | none |",
              "|---" * (len(C.TASKS[task]["intents"]) + 2) + "|"]
        for it in C.TASKS[task]["intents"]:
            m = np.asarray(gold) == it
            sub = lanes[m]
            tot = max(1, m.sum())
            cells = [f"{100*np.mean(sub == l):.1f}%" for l in C.TASKS[task]["intents"]]
            none = 100 * np.mean(sub == -1)
            L.append(f"| {it} | " + " | ".join(cells) + f" | {none:.1f}% |")
        L.append("")

    (outdir / "table.md").write_text("\n".join(L) + "\n")
    np.savez_compressed(outdir / "raw" / "per_row_ndcg10.npz",
                        **{k: v for k, v in per_row_store.items() if not k.startswith("__lane__")},
                        gold=np.asarray(gold), row_id=np.asarray([r for r, _ in rows]))
    print("\n".join(L))
    print(f"\nwrote {outdir}/table.md, table.csv, bootstrap_vs_single.json")


if __name__ == "__main__":
    main()
