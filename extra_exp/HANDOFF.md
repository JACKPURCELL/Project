# Handoff — read before starting the rebuttal experiments

From the session of 2026-08-10 that produced `reports/protocol_eval/`, `reports/protocol_eval_peak/`,
`reports/prompt_ab/`, `reports/amazon_aru/` and `reports/fusion/CONCAT_amazon.md`. Its job is to stop
you rediscovering landmines and re-deriving results that already exist.

Nothing is running on the GPUs as of the end of that session. Check anyway:

```bash
ps -eo cmd --no-headers | grep -c "[m]ain_ppo"      # 0 means free
```

`pgrep -fc PATTERN` prints `0` *and* exits non-zero on no match, so `X=$(pgrep -fc P || echo 0)`
gives `"0\n0"` and every `[ "$X" -eq 0 ]` fails. Use the `ps | grep -c` form. **Never kill trainers
by pattern — serialise by waiting.**

---

## 1. Checkpoint inventory (rebuttal §0 asks for exactly this)

`merged=[...]` lists the steps that already have `actor/merged_hf/` — evaluation needs a merged HF
dir, **not** `global_step_N`. To merge another step:

```bash
CUDA_VISIBLE_DEVICES="" python -m verl.model_merger merge --backend fsdp \
  --local_dir checkpoints/<exp>/global_step_<N>/actor \
  --target_dir checkpoints/<exp>/global_step_<N>/actor/merged_hf
```

| role | experiment dir | ckpts | merged |
|---|---|---|---|
| **MIND** per-intent (main model, "v7") | `mind_candidate_aware_intent_next1_v7_subcat_400step` | 20 | 180, 320, 400 |
| MIND single-query multi | `mind_single_query_multi_400step` | 20 | 400 |
| MIND v8 — ARU reward | `mind_v8_aru_400step` | 20 | 260, 400 |
| MIND v10 — plan B keyword injection | `mind_v10_v7reward_augment_400step` | 20 | 400 |
| MIND v11 — no std-norm | `mind_v11_nostdnorm_400step` | 20 | 240, 400 |
| MIND v13 — rollout.n=8 | `mind_v13_n8_400step` | 20 | 400 |
| **Amazon** per-intent (baseline) | `amazon_multi_intent_400step` | 20 | 400 |
| Amazon single-query multi | `amazon_single_query_multi_400step` | 20 | 240, 400 |
| Amazon ARU | `amazon_aru_smoke_2step` ⚠ | **1** | 400 |
| **ESCI** per-intent | `esci_multi_intent_400step` | 20 | 220, 400 |
| ESCI single-query | `esci_single_query_400step` | 20 | 400 |

Earlier lineage (v1/v5/v6/session/divsample) is also under `checkpoints/`; v7 is the main model.
Everything above is seed 42, 400 steps, `save_freq=20` — **except** `amazon_aru_smoke_2step`.

⚠ **`amazon_aru_smoke_2step` is not a smoke test.** `run_amazon_aru.sh` reads
`TOTAL_TRAINING_STEPS`, not `TOTAL_STEPS`, so a "2-step smoke" silently became the full 400-step ARU
run. It is correct in every other respect and **is the Amazon ARU arm**. It was also launched with
`SAVE_FREQ=1000`, which is why only step 400 exists.

---

## 2. Landmines, all hit on 2026-08-10, all silent

**a. `EXPERIMENT_NAME` and `CKPT` are separate variables; MIND scripts use `EXPERIMENT`.**
`run_amazon_aru.sh` / `run_esci_aru.sh` originally hard-coded `CKPT` to the *baseline* directory, so
renaming the experiment moved the logs but not the checkpoints. `resume_mode=auto` then found the
baseline's `global_step_400`, declared training complete in 0 seconds, ran one validation and exited
**rc=0**. One trained step would have overwritten the baseline. Both are fixed
(`CKPT=$PROJ/checkpoints/$EXPERIMENT_NAME`). Check both variables, and check which name your script
uses, before every launch.

**b. Env-var names differ between the MIND and Amazon/ESCI script families** — `TOTAL_STEPS` vs
`TOTAL_TRAINING_STEPS`, `EXPERIMENT` vs `EXPERIMENT_NAME`, and Amazon hard-codes `test_freq`. An
unrecognised override is ignored in silence. Grep the script before overriding anything.

**c. A clean exit code proves nothing.** Four separate failures that day exited 0 while doing
nothing useful: resume-from-baseline, a rollout hook patched into the wrong trainer class, a
"2-step" run that was 400, and a "400-step" run that was 0. Gate on evidence the work happened — a
metric only the new path emits, a non-zero step count — never on `rc`.

**d. `/home/ubuntu/verl` has local patches.** `git checkout` there deletes them silently. Saved at
`patches/verl_rollout_augment.patch`:
- `v1/agent_loop_tq.py` — plan-B keyword injection at generation time, off unless
  `+algorithm.rollout_augment.enable=True`
- `v1/trainer_base.py` — skips `calculate_debug_metrics` when that hook is on
- `metric_utils.py` — drops `None` in validation aggregation and prints which key. Without it one
  `None` kills a run inside `np.mean` naming neither the metric nor the step.

**e. Evaluation invocation gotchas.** `--test-glob` must be **relative** (`Path().glob` rejects
absolute patterns) and the working directory must be the project root; `--checkpoint` must point at
`.../actor/merged_hf`.

---

## 3. Reuse these

- **`scripts/eval_candidate_aware_testset.py`** (MIND) and **`eval_amazon_multi_intent_testset.py`**,
  **`eval_esci_multi_intent.py`** — the protocol behind the paper's numbers: 512/intent, greedy.
  `--dump-rows` writes per-row `{i, intent, truncated, parsed, ndcg10}`.
  **§0 of the spec asks whether intermediate artefacts are persisted: partly.** Per-row NDCG@10 yes,
  the top-1000 ranked lists the A-group needs, no. Extending `--dump-rows` to emit
  `topk_ids/topk_scores/target_global_ranks` is the smallest change that unblocks A1/A2/A3, and is
  worth doing before anything else so the rest is offline.
- **`scripts/paired_compare.py`** — per-row paired comparison on identical rows: paired mean
  difference, SE, up/down/tied counts, sign test. The spec's paired bootstrap is this plus
  resampling. Keep the tied count: a shift carried by a handful of rows reads identically to a broad
  one until you count them (on Amazon, 1,896 of 2,048 rows were tied).
- **`scripts/make_prompt_variants.py`** — writes MIND test parquets with one extra requirement line,
  for zero-shot prompt A/Bs.

---

## 4. Results already established — do not re-run

### MIND, 2048 rows, paired against v7, all arms at step 400

| arm | change vs v7 | macro | paired d | parsed-only |
|---|---|---|---|---|
| v7 | baseline `0.6·NDCG@10 + 0.4·AUC` | 0.4378 | — | — |
| **v10** | **+ plan B keyword injection** | **0.4474** | +0.0096 ±0.0129 | **+0.0240 ±0.0121** |
| v13 | `rollout.n` 4→8 | 0.4236 | −0.0142 ±0.0111 | −0.0117 |
| v11 | `norm_adv_by_std_in_grpo=False` | 0.4226 | −0.0152 ±0.0119 | −0.0117 |
| v8 | ARU reward | 0.4219 | −0.0159 ±0.0109 | −0.0144 |
| prompt: pool / prose / append | one added requirement line, zero-shot | 0.4259 / 0.4224 / 0.3162 | — | all cross zero |

`parsed-only` restricts to rows both arms parsed, separating retrieval quality from format breakage.
Seven interventions, one works — and it is the only one derived from an offline measurement rather
than a mechanism argument.

### Checkpoint selection on the in-training validation set does not transfer

| arm | val peak | VAL says peak−last | PROTOCOL says peak−last (2048 rows) |
|---|---|---|---|
| v7 | 320 | **+0.0060** | **−0.0198** ±0.0090, p<0.001 |
| v8 | 260 | **+0.0198** | −0.0056 ±0.0104, p=0.142 |
| v11 | 240 | **+0.0156** | −0.0153 ±0.0099, p=0.294 |

Three arms, validation predicts a gain every time, the protocol delivers a loss every time. Only v7
is individually significant, but the sign is consistent. So **step-400-for-everything is the clean
comparison** — no selection, no selection bias — and the table above stands as reported.
The claim this supports is narrow: *a 128-row (32/intent) validation set cannot support checkpoint
selection.* It says nothing about selection on a properly sized validation set.
(v10's val peak already **is** step 400, so it is the one arm with nothing to swap.)

### Amazon: two independent interventions, same wall

- **ARU reward** (`reports/amazon_aru/`, both arms at step 400, paired 2048 rows): NDCG@10
  −0.0003 ±0.0048, p=0.466, **1,896/2,048 rows tied**. Median rank improves 2,815→2,638 (complementary
  −435). Training-time validation shows mean target rank falling 11,478→7,754 monotonically.
- **Keyword concat, offline** (`reports/fusion/CONCAT_amazon.md`): ten variants, none positive on
  NDCG@10 or recall@100; median rank 2,592→2,007; the `shuf` control (another user's keywords) is
  negative throughout, so the keywords do carry information.

Both move the middle of the rank distribution and neither reaches the head. On a 44k catalogue,
93% of targets sit outside the top ten and **NDCG@10 has no resolution there**. MIND's pool is 39
items where top-10 is 26% of the pool — so **MIND's concat gain is partly an artefact of pool size**.
That boundary is worth more in the paper than the positive result alone. If Amazon reports only
NDCG@10, no method change will ever be measurable on it.

### Dead ends, measured

- **Prompting cannot buy the concat behaviour.** All three zero-shot prompt variants are
  indistinguishable from baseline *on rows that parsed*; their entire damage is format breakage.
  Asking for a trailing bare keyword list drops parse success to 0.705 — the same failure that costs
  v10 most of its gain (personalized parse 0.957→0.842, and every extra failure is a truncation).
- **Using the impression pool is dead both ways**: hard selection
  (`reports/fusion/POOLSELECT_mind.md` — every rule loses to plain history keywords; oracle 0.9633)
  and the soft prompt variant (inert, −0.0068 ±0.0068).

---

## 5. The thing that matters most for A1

**Every number above is measured under oracle routing** — per-intent macro, i.e. the ground-truth
intent label picks which lane to read. That is exactly A1's criticism, and on Beauty/MIND the labels
are themselves defined by target-item attributes.

Do **A1 before the C group**. It probably does not change the *ordering* of the arms — they all share
the protocol — but it changes what the absolute numbers mean and how strongly anything above can be
claimed. Re-reading §4 through A1's protocol is part of A1's output.

---

## 6. Measurement discipline that cost a day

In-training validation on MIND is `data.val_max_samples=128` — **32 rows per intent**. Two days of
comparisons ran on it before anyone checked. It disagrees with the real protocol even in level
(v7: 0.4220 there, 0.4378 under the protocol) and it **reversed the sign** of two intent-level
results the 2048-row protocol later contradicted. Never conclude from it, and never select on it.

The "±" to quote is the standard error of the **paired per-row difference**. The spread of a run's
validation points across checkpoints contains no test-set sampling error at all and is not a
substitute.
