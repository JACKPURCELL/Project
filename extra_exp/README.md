# extra_exp — index

Work done overnight 2026-08-10/11 against `INTENT-Q-rebuttal-experiments.md`.

| read this | for |
|---|---|
| **`RESULTS.md`** | the consolidated read: every experiment, what it found, and what the paper should say |
| **`GENERALISATION.md`** | the answer to "does this only work on Beauty" (2026-08-12/14): four new datasets — Video Games, Clothing, Sports, and non-Amazon Steam — plus BLAIR as a third retriever family. Decomposition significant on all four after training; a Beauty-trained policy transfers with no retraining; per-category training only pays off across a domain boundary |
| **`C4_RESULTS.md`** | Amazon-C4 as a fourth task (2026-08-12): three candidate lane sets zero-shot on 4B and Sonnet, the v1 GRPO run, and why C4 belongs in the paper as boundary evidence rather than a fourth win |
| `RECON.md` | §0 of the spec — entry points, intent-label code, retrieval index, checkpoints, and what the artefact dump changed |
| `HANDOFF.md` | the previous session's landmines (still accurate; all of them were hit or avoided again) |
| `INTENT-Q-rebuttal-experiments.md` | the spec this was run against |

## Where the outputs live

```
results/rebuttal/
  raw/                     §0 intermediate artefacts: <task>__<arm>.jsonl + .npz
  A1_fusion/<task>/        A1 + A2 + A3 + B4 — table.md, table.csv, bootstrap.json, NOTES.md
  A3_stats/                dataset_stats.md — split sizes, catalogue sizes, and all of F1
  C_dilution/<task>/       C1 geometry, C2 overlap, C3 attribution, C4 rank shift + NOTES.md
  G_gating_diversity/      G3 gating curve, G5 coverage/popularity + NOTES.md
  E1_baseline/NOTES.md     the Beauty single-query collapse, diagnosed
  F2_cases/<task>.md       generated-query case studies, wins and failures
  F3_appendix/             appendix_repro.md — hyper-parameters, prompts, reward, data rules
  F4_curves/               training curves (PNG + curves.csv)
  F5_latency/              single-request latency and cost
  G2_cross_retriever/      bge-base / e5-large re-ranking of the same queries
paper/figs/overview.pdf    F6 — Figure 1, wired into paper/main.tex
```

## Reproducing any of it

```bash
# 1. persist the artefacts (needs GPUs + the embedding service on :8001)
bash scripts/rebuttal/chain_dump_all.sh
bash scripts/rebuttal/chain_after_dumps.sh     # B3, G2, F5, ESCI full split, then D1

# 2. everything else is offline and idempotent
bash scripts/rebuttal/run_offline.sh
/home/ubuntu/miniconda3/envs/plot/bin/python scripts/rebuttal/f6_overview_figure.py
```

`scripts/rebuttal/` holds all of it: `common.py` (task registry, prompt rebuilding, parsers),
`dump_artifacts.py` (§0), `fusion.py` (fusion strategies + paired bootstrap), then one script per
experiment group.

## Two habits worth keeping

**Gate on evidence, never on `rc`.** Every dump re-derives the published oracle macro and prints
`FAILED GATE` on a drift over 0.005; both training launchers check a metric only the new code path
can produce. This caught nothing tonight, which is the point — last session four separate failures
exited 0 while doing nothing.

**Set `CKPT` and `EXPERIMENT_NAME` together.** The Amazon/ESCI launchers default `CKPT` to the
*baseline* directory, so renaming the experiment alone moves the logs and not the checkpoints, and
`resume_mode=auto` then declares training complete in zero seconds.
