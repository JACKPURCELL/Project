"""Stage 0 of the Sonnet-distillation question: is there anything to distil on MIND?

Table 3 says Sonnet zero-shot beats our v7 policy by +0.050 on Exploratory and +0.033 on
Zeitgeist, but an average says nothing about whether that is many small wins (a teacher a
student can imitate) or a few large ones (a teacher whose wins survive no filter). This
scores both arms row by row on the SAME 2,048 gold-lane rows and reports the distribution.

No generation and no training: Sonnet's queries come from the cache written by
`eval_candidate_aware_testset_sonnet.py` (v7 prompts, so the teacher saw exactly the student's
input), and the v7 queries plus their candidate pools come from the A1 dump. The two files were
verified to cover the same 2,048 (impression, gold intent) pairs.

Gate: the recomputed macros must reproduce the published 0.460 (Sonnet) and 0.438 (v7). If they
drift by more than 0.005 the scoring path here is not the published one and nothing below counts.

Run: python scripts/stage0_sonnet_distill_probe.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input  # noqa: E402

INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]
PUBLISHED = {"sonnet": 0.460, "v7": 0.438}
SONNET_CACHE = ROOT / "reports/_sonnet_v7_cache.jsonl"
V7_DUMP = ROOT / "results/rebuttal/raw/mind__intentq.jsonl"
OUT_MD = ROOT / "reports/stage0_sonnet_distill_probe.md"
OUT_JSON = ROOT / "results/rebuttal/stage0_sonnet_distill_probe.json"


def ndcg(ranked, targets, k=10):
    if not targets:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in targets)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(targets), k) + 1))
    return dcg / idcg if idcg else 0.0


def main() -> None:
    sonnet_q = {}
    for line in SONNET_CACHE.open():
        if line.strip():
            r = json.loads(line)
            sonnet_q[r["key"]] = r["q"]

    rows = []
    for line in V7_DUMP.open():
        r = json.loads(line)
        if r["intent"] != r["gold_intent"]:
            continue                                   # published protocol: score the gold lane
        key = f'{r["row_id"]}_{r["intent"]}'
        if key not in sonnet_q:
            continue
        rows.append({"key": key, "intent": r["intent"], "pool": [str(x) for x in r["pool_ranked"]],
                     "targets": set(str(x) for x in r["target_ids"]),
                     "v7_query": r["query_text"] or "", "sonnet_query": sonnet_q[key]})
    print(f"paired rows: {len(rows)}", flush=True)

    # embed the teacher queries; empty ones score zero, exactly as the published run treated them
    cli = EmbeddingClient()
    live = [i for i, r in enumerate(rows) if r["sonnet_query"].strip()]
    qemb = {}
    for s in range(0, len(live), 64):
        ch = live[s:s + 64]
        for i, e in zip(ch, cli.embed([query_input(rows[i]["sonnet_query"]) for i in ch])):
            qemb[i] = np.asarray(e, dtype=np.float32)
        if (s // 64) % 5 == 0:
            print(f"  embedded {min(s + 64, len(live))}/{len(live)}", flush=True)

    news = NewsEmbeddingCache()
    per = defaultdict(list)
    for i, r in enumerate(rows):
        # v7's rank comes straight from the dump's own ranked pool
        v7 = ndcg(r["pool"], r["targets"])
        if i in qemb:
            ids, emb = news.get(r["pool"])
            if ids:
                order = np.argsort(-(emb @ qemb[i]), kind="mergesort")
                so = ndcg([ids[j] for j in order], r["targets"])
            else:
                so = 0.0
        else:
            so = 0.0
        per[r["intent"]].append((v7, so, len(r["v7_query"].split()), len(r["sonnet_query"].split())))

    out = {"n": len(rows), "per_intent": {}}
    md = ["# Stage 0 — is there anything to distil from Sonnet on MIND?", "",
          f"Same {len(rows)} gold-lane rows for both arms; Sonnet's queries were written from the "
          "v7 prompt, so teacher and student saw identical input.", "",
          "| intent | n | v7 | Sonnet | Δ | Sonnet wins | ties | v7 wins | mean gain on wins | "
          "v7 words | Sonnet words |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    macro_v7, macro_so = [], []
    for it in INTENTS:
        d = per[it]
        if not d:
            continue
        v7 = np.array([x[0] for x in d]); so = np.array([x[1] for x in d])
        win = so > v7 + 1e-9; loss = v7 > so + 1e-9; tie = ~(win | loss)
        gain = float((so[win] - v7[win]).mean()) if win.any() else 0.0
        macro_v7.append(v7.mean()); macro_so.append(so.mean())
        out["per_intent"][it] = {"n": len(d), "v7": float(v7.mean()), "sonnet": float(so.mean()),
                                "delta": float(so.mean() - v7.mean()), "wins": int(win.sum()),
                                "ties": int(tie.sum()), "losses": int(loss.sum()),
                                "mean_gain_on_wins": gain,
                                "v7_words": float(np.mean([x[2] for x in d])),
                                "sonnet_words": float(np.mean([x[3] for x in d]))}
        md.append(f"| {it} | {len(d)} | {v7.mean():.4f} | {so.mean():.4f} | "
                  f"{so.mean() - v7.mean():+.4f} | {win.sum()} ({win.mean():.0%}) | {tie.sum()} "
                  f"({tie.mean():.0%}) | {loss.sum()} ({loss.mean():.0%}) | {gain:+.4f} | "
                  f"{np.mean([x[2] for x in d]):.0f} | {np.mean([x[3] for x in d]):.0f} |")
    mv7, mso = float(np.mean(macro_v7)), float(np.mean(macro_so))
    out["macro"] = {"v7": mv7, "sonnet": mso}
    md.append(f"| **MACRO** | | **{mv7:.4f}** | **{mso:.4f}** | **{mso - mv7:+.4f}** | | | | | | |")

    drift = {"sonnet": abs(mso - PUBLISHED["sonnet"]), "v7": abs(mv7 - PUBLISHED["v7"])}
    gate = "PASS" if max(drift.values()) <= 0.005 else "FAILED"
    out["gate"] = {"status": gate, "drift": drift, "published": PUBLISHED}
    md += ["", f"**Gate {gate}** — recomputed Sonnet {mso:.4f} against published "
           f"{PUBLISHED['sonnet']}, v7 {mv7:.4f} against {PUBLISHED['v7']}; "
           f"max drift {max(drift.values()):.4f}."]

    OUT_MD.write_text("\n".join(md) + "\n")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print("\n".join(md))
    print(f"\nwrote {OUT_MD} and {OUT_JSON}")


if __name__ == "__main__":
    main()
