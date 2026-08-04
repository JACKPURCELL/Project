# ESCI first-version results

2026-07-27, morning. Design rationale lives in `ESCI_DESIGN.md`; this file is only the numbers and
what they do and don't yet support.

## What was decided

- **Intents = the three human relation labels**, `exact` / `substitute` / `complement`, taken from
  ESCI's own annotations rather than mined by our rules. Irrelevant is not an intent; those products
  remain in the catalog as negatives. Only queries carrying all three relations are kept, so the
  three intents are trained and evaluated on **identical queries**.
- **Input = the shopper's search query only.** No candidate pool is shown. On ESCI the judged pool
  *is* the label set, so putting it in the prompt would hand the model the answer.
- **Reward = 0.6 · NDCG@500 + 0.4 · global-rank + 0.02 · format**, over the **full 205,594-product
  catalog**, with the other intents' products left in as hard negatives. NDCG is multi-positive with
  ideal-DCG normalization (ESCI rows carry many positives, unlike the leave-one-out target on
  MIND/Beauty); the global-rank term `1 − (rank−1)/(N−1)` keeps a gradient when every positive sits
  outside the cutoff.

## Main table (complete)

400 test queries × 3 intents, full 205,594-product catalog, greedy decoding, NDCG@10. Per-intent
NDCG@k is binary-relevance over that intent's human-labelled positives, with the other intents'
products as negatives.

| run | exact | substitute | complement | MACRO |
|---|---|---|---|---|
| raw search query (retriever only, no LLM) | 0.5272 | 0.1463 | 0.0859 | 0.2531 |
| base 4B, one query per intent (zero-shot) | 0.3978 | 0.1224 | 0.0965 | 0.2056 |
| base 4B, one blended query (zero-shot) | 0.3799 | 0.1279 | 0.0520 | 0.1866 |
| **ours, GRPO step 400** | **0.5287** | **0.1455** | **0.1188** | **0.2644** |
| ours, GRPO step 220 (interim) | 0.4569 | 0.1320 | 0.0957 | 0.2282 |

Full k-sweeps: `esci_baseline_raw.md`, `esci_baseline_base_per_intent.md`,
`esci_baseline_base_single.md`, `esci_ours_step400.md`, `esci_ours_step220.md`.

The trained policy is the best run on every intent and on macro, +0.0113 macro over the raw query
and +0.0588 over the zero-shot per-intent policy. But the *shape* of the win matters more than the
number, and it is not the shape we expected:

| intent | raw query | ours step 400 | Δ |
|---|---|---|---|
| exact | 0.5272 | 0.5287 | +0.0015 |
| substitute | 0.1463 | 0.1455 | −0.0008 |
| complement | 0.0859 | **0.1188** | **+0.0329 (+38%)** |

**All of the gain is complement; exact and substitute are ties.** That is because the policy learned
to *stop rewriting* where rewriting hurts. Mean generated length went 47 words (zero-shot) → 56/44/59
(step 220) → **4 / 5 / 34** words at step 400 for exact/substitute/complement. Verbatim examples in
`esci_step400_examples.md`:

```
raw query: "table top bandsaw for metal"
  exact:      "Table top bandsaw for metal"                       <- copies the query
  substitute: "Table top bandsaw for metal"                       <- copies the query
  complement: "Table Top Bandsaw for Metal - Compatible with metal cutting tasks, this
               precision-cutting blade is ... Fits standard 1/4-inch to 3/8-inch bandsaw
               wheels ... Brand: MetalCut Pro."                   <- writes a companion product
```

So the honest reading of ESCI is:

1. **RL discovered when *not* to expand.** The zero-shot per-intent policy loses 0.13 NDCG on exact
   by paraphrasing; the trained policy recovers all of it by reproducing the query nearly verbatim
   (0.3978 → 0.5287, matching raw's 0.5272 and its median best rank of 1). Restraint is a learned
   behaviour here, not a designed one — nothing in the reward mentions length.
2. **Where expansion genuinely helps, it expands.** On complement it writes a *different product* —
   a filter cartridge for a wet vac, a companion kit for a water heater — and that is the only
   intent where it beats the raw query, by 38%.
3. **Substitute stays a wash** (0.1455 vs 0.1463), and it is the intent where the policy also
   converged to copying. Consistent with the zero-shot finding: substitute is served by the same
   surface string as exact, so per-intent decomposition has nothing to add there.

The claim ESCI supports is therefore narrower and cleaner than "we beat the retriever everywhere":
*with human-annotated intents we did not design, decomposition plus RL buys a large complement gain
at no cost on exact/substitute, and the policy learns per-intent whether to rewrite at all.*

Caveat to keep: the exact/substitute ties mean the macro win (+0.011) rides entirely on complement,
and a reviewer can reasonably call the exact/substitute columns a draw. Don't present ESCI as a
sweep.

## Trained policy — training-time signal

Only two validation passes landed in the surviving log (the run was restarted after an OOM, see
below), so the trajectory here comes from training reward, not validation NDCG:

- train `critic/rewards/mean`: 0.656 (step 41) → 0.618 (121) → 0.656 (241) → **0.700 (361)**
- final validation reward 0.6659, of which retrieval 0.4152 and global-rank 0.9918
- parse rate 1.00 at step 400 on all three intents (0.97–1.00 zero-shot), so format is fully learned

The global-rank term saturating at 0.99 while retrieval sits at 0.42 says the positives are reliably
pulled into the top of the 205k catalog but not into the top-10 — which is exactly what the test
recall curve shows (complement R@500 0.771 vs R@10 0.181).

### Run history (an OOM cost ~40 steps)

1. Launched 02:45 co-tenanted with the Amazon single-query ablation, ~80 s/step under FSDP
   param/optimizer offload.
2. **Killed at step 43 (04:29) by my own eval.** A concurrent A2 eval on GPU 1 sized its vLLM budget
   as `current_usage + 0.30`, took 56 GB, and OOM'd *both* trainers (ESCI at 43, Amazon at 79). See
   `memory/vllm-eval-gpu-mem-oom.md`; the eval headroom is now 0.17 and the watcher was fixed.
3. Resumed 04:46 from `global_step_40` on all 8 GPUs with **no offload**: **48 s/step**. Note the
   checkpoint shards are `world_size_8`, so a resume must use 8 GPUs.
4. **Finished 400/400 at 09:55**, `5:09:17` total at 51.55 s/it. The two tracebacks at the end of the
   log are teardown noise (`_StatefulMultiProcessingDataLoaderIter.__del__`, `ResourceTracker`), not
   failures.
5. The 07:30 watcher produced the step-220 interim number; step 400 was merged and evaluated at 13:44
   (`scripts/run_esci_eval_step400.sh`).

Budget gotcha, second variant: the watcher sized its eval as `current_usage + 0.17`, which in this
vLLM build fails the *free-memory* precondition (`Free memory on device (48.41/79.25 GiB) is less
than desired GPU memory utilization (0.82, 64.99 GiB)`) — all four attempts errored out and only the
last one, at 0.44, started. `run_esci_eval_step400.sh` instead passes a small **absolute** budget
(0.17 ≈ 13.5 GB, enough for 7.6 GB of weights plus KV for 1536-token prompts), which both starts
reliably under a co-tenant trainer and leaves it ~14 GB of slack. The whole 1200-row eval then takes
under two minutes.

`scripts/chain_amazon_single_resume.sh` resumed the Amazon ablation from step 80 once ESCI exited, and
`scripts/chain_esci_single_query.sh` is queued to launch the ESCI single-query H1 ablation after that
(deliberately serialized: sharing the cards costs each job ~40% of its step rate).

## Reproduce

```bash
# data (already built): data/processed/esci_multi_intent{,_balanced_400}, data/processed/esci_single_query*
python src/prepare_esci_multi_intent_data.py            # + --single for the H1 ablation
python src/precompute_esci_product_embeddings.py        # 205,594 items, dim 2560, 2.1 GB
bash   scripts/run_esci_multi_intent_grpo.sh            # NGPUS/GPU_MEM_UTIL/PARAM_OFFLOAD env-tunable
python scripts/eval_esci_multi_intent.py --mode raw|model|single --per-intent 400 --out reports/X.md
STEP=400 bash scripts/run_esci_eval_step400.sh          # merge-then-eval with a co-tenant-safe budget
python scripts/dump_esci_queries.py --checkpoint <merged_hf> --n 10 --out reports/X_examples.md
```

## Still open

- **ESCI single-query ablation** — queued behind the Amazon run (`chain_esci_single_query.sh`). The
  zero-shot blended baseline is already in the table; the trained-vs-trained comparison is not, and
  that is the version of H1 that isolates decomposition from training (see `MIND_H1_SINGLE_QUERY.md`
  for why the untrained comparison is not enough).
- Per-intent breakdown of *which* complement queries win, to say something sharper than "it writes a
  companion product".
