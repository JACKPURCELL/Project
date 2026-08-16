# RECON — code survey before the rebuttal experiments

Answers §0 of `INTENT-Q-rebuttal-experiments.md`. Everything below was read out of the repository,
not recalled. Names in `backticks` are real paths.

Throughout, **Beauty = `amazon`** in the code. The three tasks are `amazon` (Amazon Beauty),
`mind` (MIND news), `esci` (Shopping Queries / ESCI).

---

## 1. Entry points

### Training

One `verl` GRPO launcher per task family, all wrapping `verl.trainer.main_ppo`:

| task | launcher | data | reward |
|---|---|---|---|
| amazon | `scripts/run_amazon_multi_intent_grpo.sh` | `data/processed/amazon_multi_intent` | `src/compute_amazon_multi_intent_reward.py` |
| mind | `scripts/run_mind_v7_subcat.sh` (v7 = main model) | `data/processed/mind_candidate_aware_intent_next1_v7` | `src/compute_mind_candidate_aware_intent_reward.py` |
| esci | `scripts/run_esci_multi_intent_grpo.sh` | `data/processed/esci_multi_intent` | `src/compute_esci_multi_intent_reward.py` |

Base policy for every arm: **`Qwen/Qwen3-4B-Instruct-2507`**. Retriever: frozen
**`Qwen/Qwen3-Embedding-4B`**, served by vLLM at `http://127.0.0.1:8001`
(`scripts/serve_mind_qwen_embedding.sh`, `--runner pooling --tensor-parallel-size 8
--gpu-memory-utilization 0.10`, i.e. ~10.5 GiB resident on each of the 8 A100s at all times).

> **Env-var trap, already paid for once** (HANDOFF §2b): MIND scripts read `TOTAL_STEPS` /
> `EXPERIMENT`; Amazon and ESCI scripts read `TOTAL_TRAINING_STEPS` / `EXPERIMENT_NAME`. An
> unrecognised override is ignored in silence. Grep the launcher before overriding anything.

### Evaluation

| task | script | protocol |
|---|---|---|
| amazon | `scripts/eval_amazon_multi_intent_testset.py` | 512 rows/intent, greedy, full 43,982-item catalogue |
| mind | `scripts/eval_candidate_aware_testset.py` | 512 rows/intent, greedy, rank the impression's candidate pool |
| esci | `scripts/eval_esci_multi_intent.py` | 400 query ids × 3 relations, greedy, full 205,594-item catalogue |

Shared CLI: `--checkpoint` (must be a **merged** `.../actor/merged_hf`, not `global_step_N`),
`--test-glob` (**must be relative** — `Path().glob` rejects absolute patterns), `--per-intent`,
`--gpu-mem`, `--out`, `--dump-rows`, `--label`, `--thinking` / `--think-parse`, `--max-tokens`.
Working directory must be the project root. Run them from the `verl_old` env with
`PYTHONPATH=$ROOT/src`.

---

## 2. Where the intent labels are constructed

### Amazon Beauty — `src/prepare_amazon_multi_intent_data.py`, rules at L138-146

```python
active = []
if tgt_cat and tgt_cat in top_cats:                                   active.append("personalized")
if tgt_cat and tgt_cat not in set(top_cats) and prev_cat \
   and lift(prev_cat, tgt_cat) >= args.complementary_lift:            active.append("complementary")
if tgt_cat and tgt_cat in trend_cats:                                 active.append("trending")
if tgt_brand and str(tgt_brand) != "nan" and tgt_brand in hist_brands: active.append("brand_loyalty")
```

with `personalized_topk=3`, `complementary_lift=2.0`, `trending_window_days=7`. All four are
functions of **target-item attributes** (`tgt_cat`, `tgt_brand`) — which is exactly the leakage A1
is about.

### MIND — `src/prepare_mind_candidate_aware_grpo_data.py`, L136-140

```python
target_by_intent = {s: sorted(set(_list(getattr(target_row, f"{s}_target"))) & set(candidates))
                    for s in SOURCES}
active_sources = [s for s in SOURCES if target_by_intent[s]]
```

The per-intent target tables are built upstream by `src/build_targets.py`,
`src/build_trending.py`, `src/build_mind_causal_zeitgeist.py`.

### ESCI — `src/prepare_esci_multi_intent_data.py`

Relations are the dataset's own human E/S/C judgements read from
`data/processed/esci_esc_rows.parquet`; there is no rule to reverse-engineer. Every query carries
all three relations by construction.

### ⚠ F1 is already answered, and the answer is "there is no adjudication"

Both writers loop `for intent in active:` and emit **one row per firing rule**. No priority, no
tie-break, no first-come. Consequences, measured in `results/rebuttal/A3_stats/dataset_stats.md`:

- **28.6%** of Amazon test samples and **40.8%** of MIND test samples fire ≥2 rules.
- Table 1's shares therefore sum to 100% because they are shares of *labelled rows*, not of
  samples or of user needs.
- Under a single-label priority order the same test set would report anywhere from 11.8% to 47.9%
  Trending on Amazon, and 42.0% to 79.9% Trending on MIND, depending only on the order chosen.

---

## 3. How retrieval works

**No FAISS anywhere.** Item embeddings are precomputed once into `.npy` and every query is a dense
matmul against the whole matrix.

| task | cache | shape | dtype |
|---|---|---|---|
| amazon | `data/processed/amazon_qwen3_embedding_4b/item_embeddings.npy` | (43,982, 2560) | float32 |
| esci | `data/processed/esci_qwen3_embedding_4b/item_embeddings.npy` | (205,594, 2560) | float32 |
| mind | `data/processed/mind_qwen3_embedding_4b/news_embeddings.npy` | (65,238, 2560) | float16 |

MIND is the odd one out: it does **not** retrieve from the 65k catalogue. Each row ranks only that
impression's candidate pool (mean 35.7 items, median 22) via `NewsEmbeddingCache.get(cand)`.
Amazon and ESCI are true full-catalogue retrieval.

Cost of one full-catalogue pass, measured on this box (A100, float32, batched on GPU):
**4.3 ms per 256 queries against 43,982 items** and **18.5 ms per 256 against 205,594** (matmul +
top-1000, A100, float32, measured — not estimated). Retrieval is not
the bottleneck; generation is. The published evaluators do it row-by-row in numpy, which is why a
2,048-row eval spends minutes there — `scripts/rebuttal/dump_artifacts.py` batches it on GPU.

Query text is wrapped per task with an instruction prefix before embedding
(`query_input()` in `src/{amazon,mind,esci}_qwen_embedding.py`) — the retriever is
instruction-aware, which is what makes B3 possible at all.

---

## 4. Checkpoint inventory

Base = `Qwen/Qwen3-4B-Instruct-2507` for every arm. All runs are seed 42, 400 steps,
`save_freq=20` unless noted. Only `actor/merged_hf` directories are loadable by the evaluators.

| task | role | experiment dir | merged steps |
|---|---|---|---|
| amazon | **INTENT-Q per-intent** | `amazon_multi_intent_400step` | 400 |
| amazon | trained single-query (H1) | `amazon_single_query_multi_400step` | 240, 400 |
| amazon | ARU reward | `amazon_aru_smoke_2step` ⚠ misnamed, is a full 400-step run | 400 |
| mind | **INTENT-Q per-intent (v7, main model)** | `mind_candidate_aware_intent_next1_v7_subcat_400step` | 180, 320, 400 |
| mind | trained single-query (H1) | `mind_single_query_multi_400step` | 400 |
| mind | v8 ARU / v10 keyword-augment / v11 no-std-norm / v13 n=8 | `mind_v8_aru_400step`, `mind_v10_v7reward_augment_400step`, `mind_v11_nostdnorm_400step`, `mind_v13_n8_400step` | see HANDOFF §1 |
| esci | **INTENT-Q per-intent** | `esci_multi_intent_400step` | 220, 400 |
| esci | trained single-query (H1) | `esci_single_query_400step` | 400 |

Earlier MIND lineage (v1/v5/v6/session/divsample) is also on disk; v7 is the main model.
To merge another step:

```bash
CUDA_VISIBLE_DEVICES="" python -m verl.model_merger merge --backend fsdp \
  --local_dir checkpoints/<exp>/global_step_<N>/actor \
  --target_dir checkpoints/<exp>/global_step_<N>/actor/merged_hf
```

**No Beauty `base single-query` or `trained single-query step 240` result is missing** — the
checkpoints exist; what was missing is the per-intent *breakdown* (B4), which is offline.

---

## 5. Are intermediate artefacts persisted? — Partly, and that was the first thing to fix

`--dump-rows` on all three evaluators writes `{i, intent, truncated, parsed, ndcg10}` per row.
That is enough for `scripts/paired_compare.py` (paired per-row differences on identical rows) and
was enough for everything in HANDOFF §4. It is **not** enough for the A or C groups: there is no
ranked list, no target rank, no query embedding, and — decisively — **only the gold lane was ever
generated**, so no fusion over m lanes is reconstructible from what exists.

So §0's rewrite was done first: **`scripts/rebuttal/dump_artifacts.py`**.

For each sampled row it generates **every** intent lane, embeds each query, retrieves, and writes

```
results/rebuttal/raw/<task>__<arm>.jsonl   one record per (row, lane)
results/rebuttal/raw/<task>__<arm>.npz     qemb (n,d) fp16; catalog tasks also topk_idx (n,1000) int32, topk_score fp16
```

Record schema (matches §0's requested format, with the two additions marked):

```json
{"task":"amazon","row_id":"<user>|<target>","arm":"intentq",
 "gold_intent":"complementary",     // diagnostic only; never read by a scoring path
 "intent":"trending",               // which lane produced this row
 "query_text":"...","query_len_words":112,"parsed":true,"truncated":false,
 "target_ids":["B0C5M9NP8F"],"target_global_ranks":[734],
 "n_target_in_catalog":1,           // added: ESCI/MIND positives can fall outside the index
 "catalog_size":43982}
```

MIND records additionally carry `pool_ranked` / `pool_scores` (the whole 39-item ranking) instead
of a top-1000, because its retrieval unit *is* the pool.

Three design points worth keeping:

1. **Sampling reproduces the published protocol byte-for-byte.** `common.sample_rows` is a copy of
   the sampling block in each evaluator (same concat order, same `np.random.default_rng(42)`, same
   per-intent `rng.choice` sequence), so the `ORACLE routing` row of A1 *is* the paper's number on
   the paper's rows. `dump_artifacts.py --expect-macro` re-derives it and prints `FAILED GATE` on
   a drift >0.005 — gating on evidence rather than on `rc` (HANDOFF §2c).
2. **Swapping a lane changes only the lane.** All three prompt families share one `USER_TEMPLATE`
   whose head holds `[INTENT]`/`[INTENT OBJECTIVE]` and whose tail holds the context. Verified on
   Amazon: for the same `(user, target)` the tails of two intent rows are identical strings. A lane
   prompt is therefore rebuilt as `new_head + stored_tail` + that lane's system prompt, never by
   re-deriving the context. The ESCI single-query rebuild was checked against the stored
   `data/processed/esci_single_query` prompts and matches exactly, system and user.
3. **Each task keeps its own parser.** MIND's is strict (`<answer>` + valid JSON or nothing);
   Amazon's and ESCI's fall back to a regex. They disagree on malformed output, so a shared
   "improved" parser would silently move every published parse rate.

### One thing the dump exposes that A1 has to handle

MIND's `target_by_intent[source]` gives each lane its **own subset** of the impression's clicked
articles. So on MIND the gold label does not only route — it also *narrows the target set*. A
no-oracle evaluation has to score against the union of articles actually clicked in that
impression, recovered from `data/processed/behaviors.parquet` (`impressions` column, `NID-1`
entries), not against any lane's subset. Amazon has one target per sample and is unaffected;
ESCI's no-oracle target is the union of the three relations' positives.

---

## 6. Reused as-is

- `scripts/paired_compare.py` — paired per-row difference, SE, up/down/**tied** counts, sign test.
  A3's bootstrap is this plus resampling. Keep the tied count.
- `scripts/make_prompt_variants.py` — MIND test parquets with one extra requirement line.
- `src/thinking_eval.py` — `render_prompts` / `parse_query_thinking` / `think_stats`.
- `src/fusion_lab.py`, `scripts/explore_fusion_{mind,amazon,esci}.py` — earlier offline fusion
  work over keyword concatenation; different question from A1 (which fuses *ranked lists*), but
  the loaders are shared.
