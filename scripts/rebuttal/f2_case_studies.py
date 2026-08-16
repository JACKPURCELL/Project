"""F2 — the case studies the paper sells but never shows.

The paper's pitch is readable natural-language queries, and it currently offers word counts only.
This writes, per task and per intent, three samples with: the input context (truncated), the base
model's zero-shot query, INTENT-Q's query, the target item, and the target's rank under each.

Selection is deliberately mixed — successes *and* failures, with at least one failure per intent
where one exists, because a case-study appendix of wins reads as cherry-picking and the known
losing lanes (ESCI Substitute, MIND Personalized) are the interesting ones.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import fusion as F

OUT = F.ROOT / "results/rebuttal/F2_cases"


def item_text(task: str, iid: str) -> str:
    if task == "amazon":
        m = item_text._cache.get("amazon")
        if m is None:
            d = pd.read_parquet(F.ROOT / "data/processed/amazon_item_meta.parquet",
                                columns=["item_id", "cat_fine", "brand", "title"])
            m = {r.item_id: f"{r.cat_fine} | {r.brand} | {r.title}" for r in d.itertuples()}
            item_text._cache["amazon"] = m
        return m.get(iid, iid)
    if task == "esci":
        m = item_text._cache.get("esci")
        if m is None:
            d = pd.read_parquet(F.ROOT / "data/processed/esci_item_meta.parquet",
                                columns=["product_id", "product_brand", "product_title"])
            m = {r.product_id: f"{r.product_brand} | {r.product_title}" for r in d.itertuples()}
            item_text._cache["esci"] = m
        return m.get(iid, iid)
    m = item_text._cache.get("mind")
    if m is None:
        import sft_common
        cfg = sft_common.load_config()
        d = pd.read_parquet(sft_common.ppath(cfg["paths"]["news_meta_parquet"]))
        m = {str(r.news_id): f"[{r.category}/{r.subcategory}] {r.title}" for r in d.itertuples()}
        item_text._cache["mind"] = m
    return m.get(iid, iid)


item_text._cache = {}


def context_of(task: str, row) -> str:
    if task == "esci":
        return f"search query: {C.ground_truth(row)['query']}"
    user = row["prompt"][1]["content"]
    i = user.find(C.CONTEXT_MARKER[task])
    j = user.find("[RETRIEVAL DESCRIPTION REQUIREMENTS]")
    return user[i:(j if j > i else len(user))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--per-intent", type=int, default=3)
    ap.add_argument("--ctx-chars", type=int, default=1100)
    args = ap.parse_args()
    task, intents = args.task, C.TASKS[args.task]["intents"]
    OUT.mkdir(parents=True, exist_ok=True)

    iq = F.Arm(task, "intentq")
    base = F.Arm(task, "base_perintent")
    sample, _ = C.sample_rows(task)
    row_of = {}
    for i in range(len(sample)):
        r = sample.iloc[i]
        row_of[(C.sample_key(task, r), r["_intent"])] = r

    L = [f"# F2 — generated query case studies: {task}", "",
         "Base = `Qwen/Qwen3-4B-Instruct-2507` zero-shot on the same prompt. Ranks are the "
         f"target's {'position in the impression pool' if iq.pool_task else 'global rank in the full catalogue'}"
         ", lower is better. Contexts are truncated for reading.", ""]

    # ---- what training actually changed about the surface form -----------------------
    # The Beauty catalogue is indexed as "Category | Brand | Title | Features | Description".
    # If the policy learns to imitate that layout, the queries stop reading like requests and
    # start reading like listings — a mechanism for the gain that is visible in the text itself,
    # and a limitation, since it is specific to how this catalogue was rendered.
    L += ["## Surface form: what training changed about how the queries are written", "",
          "| arm | queries using the catalogue's `|` field separator | mean words | parse rate |",
          "|---|---|---|---|"]
    for label, arm in (("base per-intent (zero-shot)", base), ("INTENT-Q", iq)):
        qs = [r["query_text"] for r in arm.recs if r["parsed"]]
        if not qs:
            continue
        L.append(f"| {label} | {100*np.mean([' | ' in q for q in qs]):.1f}% | "
                 f"{np.mean([len(q.split()) for q in qs]):.1f} | "
                 f"{np.mean([r['parsed'] for r in arm.recs]):.3f} |")
    L.append("")
    csv = []
    for it in intents:
        cand = []
        for key in iq.rows:
            if key[1] != it:
                continue
            a, b = iq.by_row.get(key, {}).get(it), base.by_row.get(key, {}).get(it)
            if a is None or b is None:
                continue
            ra, rb = iq.recs[a]["target_global_ranks"], base.recs[b]["target_global_ranks"]
            if not ra or not rb:
                continue
            cand.append((key, a, b, min(ra), min(rb)))
        if not cand:
            continue
        wins = sorted([c for c in cand if c[3] < c[4]], key=lambda c: c[3])
        losses = sorted([c for c in cand if c[3] > c[4]], key=lambda c: -c[3])
        n_fail = 1 if args.per_intent >= 3 else 0
        picked = wins[:args.per_intent - n_fail] + losses[:n_fail]
        L += [f"## {it}", "",
              f"({len(wins)} of {len(cand)} sampled rows improve under INTENT-Q; "
              f"{len(losses)} get worse.)", ""]
        for n, (key, a, b, ra, rb) in enumerate(picked, 1):
            row = row_of[key]
            tgt = ", ".join(item_text(task, t) for t in iq.recs[a]["target_ids"][:3])
            tag = "**win**" if ra < rb else "**failure case**"
            ctx = context_of(task, row)
            L += [f"### {it} #{n} — {tag} (target rank {rb} → {ra})", "",
                  "```", ctx[:args.ctx_chars].strip() + ("\n… (truncated)" if len(ctx) > args.ctx_chars else ""),
                  "```", "",
                  f"- **target**: {tgt}",
                  f"- **base zero-shot query** (rank {rb}): {base.recs[b]['query_text'] or '*(unparseable)*'}",
                  f"- **INTENT-Q query** (rank {ra}): {iq.recs[a]['query_text'] or '*(unparseable)*'}", ""]
            csv.append(dict(task=task, intent=it, kind="win" if ra < rb else "failure",
                            row_id=key[0], rank_base=rb, rank_intentq=ra,
                            query_base=base.recs[b]["query_text"],
                            query_intentq=iq.recs[a]["query_text"], target=tgt))
    (OUT / f"{task}.md").write_text("\n".join(L) + "\n")
    pd.DataFrame(csv).to_csv(OUT / f"{task}.csv", index=False)
    print(f"wrote {OUT}/{task}.md ({len(csv)} cases)")


if __name__ == "__main__":
    main()
