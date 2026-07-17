# MIND Multi-Intent Query Generation: Claude Handoff

> Snapshot: 2026-07-16 21:55 PT. Read this document before changing or resuming training.

## 0. Executive Summary

The project trains one shared LLM policy to generate internal retrieval descriptions for four recommendation intents:

- `Personalized`
- `Exploratory`
- `Trending`
- `Zeitgeist`

The policy is not a direct item reranker. It outputs retrieval text, and a frozen `Qwen/Qwen3-Embedding-4B` retriever embeds that text and ranks news by cosine similarity. The policy is `Qwen/Qwen3-4B-Instruct-2507`, trained directly with GRPO without SFT warmup and without explicit thinking output.

There are three completed candidate-blind designs and one current candidate-aware design:

| Version | Candidate content visible to policy | Horizon | Main change | Best comparable result |
|---|---:|---|---|---:|
| Semantic V3 | No | intent-matched clicks 0-4 | Shared prompt, semantic + NDCG reward | Common test NDCG@10 `0.3776` |
| Intent-causal V1 | No | P/E: 0-4; T/Z: current click | Separate intent prompts and causal dynamic context | Common test NDCG@10 `0.3757` |
| Balanced-reward V2 | No | P/E: 0-4; T/Z: current click | Balanced batches and rank-percentile reward | Common test NDCG@10 `0.3947` |
| Candidate-aware next-1 | Yes, current impression only | current click only | Separate rollout per intent; candidate-aware query | Fixed-val early best NDCG@10 `0.3682` at step 30 |

The first three versions are directly compared on one common 256-row test set. The current version is not directly comparable because it changes candidate visibility, target horizon, and validation rows.

Current training is **not running**. It completed validation at step 130, continued training through step 137, and then ended without a Python traceback in the captured log. Latest recoverable checkpoint: `global_step_125`.

### 0.1 Conclusions Claude Should Carry Forward

1. **Direct GRPO can improve retrieval-query generation without SFT.** Semantic V3 is the cleanest proof: its 20-step mean sampled training reward rose from about `0.378` to `0.441`, while its fixed validation NDCG@10 improved from `0.3059` to `0.3796`. This is not merely format learning.
2. **Balanced-reward V2 is the strongest completed candidate-blind model, not necessarily the best reward formula.** It reached common-test NDCG@10 `0.3947`, but reward, data balance, sample order, and GRPO advantage normalization changed together. The gain cannot be attributed to rank percentile alone.
3. **Causal correctness made the task more defensible but did not automatically improve retrieval.** Intent-causal V1 removed invalid dynamic context and separated intent prompts, yet its common-test NDCG@10 (`0.3757`) was essentially tied with V3 (`0.3776`). A cleaner task can be harder.
4. **The old next-5 and current next-1 numbers answer different questions.** Old P/E next-5 asks one query to predict multiple clicked moments without seeing their candidate text. Current next-1 asks one query to discriminate clicked news inside the visible current impression. Never claim one is better by comparing their raw NDCG values.
5. **The current candidate-aware run shows an early gain, then regression.** Fixed-validation NDCG@10 peaked at `0.3682` on step 30 versus base `0.3407`, remained strong at step 80 (`0.3644`), and fell to `0.3298` by step 130. This supports early checkpoint selection, not a claim of stable 400-step improvement.
6. **Mixed reward and ranking metrics can disagree.** Current Recall@5 peaks at step 80 while NDCG peaks at step 30. The semantic component can increase total reward even when clicked news is not in top 10. Select checkpoints on the declared primary validation metric, currently macro NDCG@10.
7. **Four intents are separately rewarded but not separately trained models.** Each `(impression, intent)` has its own four-rollout GRPO group; all groups update one shared policy. This fixes within-response credit mixing while retaining parameter sharing.

## 1. Non-Negotiable Task Definition

1. Keep the policy as an internal retrieval-query/description generator. Do not silently convert it into an LLM item-ID reranker.
2. One shared policy serves all four intents.
3. In the valid per-intent designs, each `(moment, intent)` is a separate prompt and a separate GRPO rollout group. The model is updated jointly across rows, but the four intent rewards are not mixed into one sequence-level advantage.
4. Output is exactly:

```text
<answer>
{"query": "..."}
</answer>
```

5. Direct RL starts from `Qwen/Qwen3-4B-Instruct-2507`; no SFT checkpoint is required.
6. Thinking is disabled. Do not require `<think>` output.
7. Frozen retrieval uses normalized `Qwen/Qwen3-Embedding-4B` vectors and cosine similarity.
8. GRPO uses four sampled completions per prompt (`rollout.n=4`).

### 1.1 Decision History Behind the Current Version

The current protocol was reached through three explicit decisions:

1. The earlier candidate-blind next-5 task was useful for proving direct RL, but it does not fully follow the standard MIND impression setting because the policy must predict unseen news inventory.
2. The project therefore moved to **candidate-aware query generation**: show exactly the content available in the current MIND impression, but require the model to produce an internal retrieval description rather than candidate IDs or a ranking.
3. The first candidate-aware implementation generated four queries jointly. It was rejected because one scalar sequence reward mixed intent credit. The accepted implementation creates four separate `(impression, intent)` rows and rollout groups while retaining one shared policy.
4. Once candidate content became visible, the horizon was fixed to **next-1/current impression**. Future impression candidates are not shown and are not used as current targets. This keeps train and inference inputs identical.

These are settled design choices for the current branch. A new experiment may ablate them, but should not silently change them and still use the current experiment name.

## 2. Shared Pipeline

```text
MIND impression timeline
  -> construct causal history/session/context
  -> assign click targets to one or more intent labels
  -> build one row per applicable (moment, intent)
  -> Qwen3-4B policy generates one retrieval description
  -> strict <answer> JSON parser extracts query
  -> Qwen3-Embedding-4B embeds query
  -> cosine similarity ranks the constrained candidate pool
  -> retrieval/semantic/format reward
  -> four-rollout within-group GRPO advantage
  -> update one shared policy
```

Candidate-blind versions hide candidate text from the model and use it only in reward/evaluation. The current candidate-aware version exposes the current impression candidate content, but never exposes click labels or original candidate IDs.

### 2.1 Exact Meaning of Next-1 and Next-5

Let `m0` be the current MIND impression and let `c0` be a clicked news item in that impression. Continue forward in the user's timeline and collect clicked events:

```text
position 0: c0, click in the current impression m0
position 1: c1, next clicked event in a later impression m1
position 2: c2, next clicked event in m2
position 3: c3, next clicked event in m3
position 4: c4, next clicked event in m4
```

Unclicked impressions may occur between these events. The positions count clicked events, not every displayed impression. The current click is position `0`; it is not skipped.

`next-5` means positions `0-4`, not “five future clicks after the current click.” Intent filtering happens after fixing this five-click horizon. For example, if only `c0` and `c3` are tagged Personalized, the Personalized row receives those two target blocks. A non-Personalized click at `c1` still occupies position 1; it is not removed and replaced by a sixth, farther-away click.

Each clicked event keeps its own originating impression pool:

```text
query -> rank candidates in m0 against target c0
query -> rank candidates in m1 against target c1
...
query -> rank candidates in m4 against target c4
final row metric = mean over applicable target blocks
```

The five impression pools are **not unioned into one pool**. One generated query is reused across the applicable blocks, and NDCG/Recall are averaged over those blocks.

`next-1` means only the current impression `m0` is used for targets and ranking. In MIND, one impression can contain more than one clicked item, so next-1 means one impression moment, not necessarily one positive news item. NDCG and Recall support a set of current positive targets.

Protocol history:

| Scheme | Personalized | Exploratory | Trending | Zeitgeist | Candidate text visible |
|---|---|---|---|---|---:|
| Semantic V3 | next-5 | next-5 | next-5 | next-5 | No |
| Intent-causal V1 | next-5 | next-5 | next-1 | next-1 | No |
| Balanced-reward V2 | next-5 | next-5 | next-1 | next-1 | No |
| Candidate-aware current | next-1 | next-1 | next-1 | next-1 | Yes, current impression only |

Why V1/V2 shortened Trending and Zeitgeist to next-1: the prompt only has causal dynamic context available at `m0`. Using that context to reward future burst/trend clicks at `m1-m4` asks the model to predict information that was not yet visible. P/E kept next-5 because stable and adjacent user interests were intended to persist across several clicks.

Why the current design uses next-1 for all four: once current candidate content is shown, the clean task is to generate four intent-specific descriptions that retrieve relevant clicked candidates inside that same impression. Showing candidates from five future impressions would leak future inventory and no longer match online inference.

### 2.2 Metric Definitions

For ranked candidates `r1...rK` and binary clicked targets `T`:

```text
Recall@K = |{r1...rK} intersect T| / |T|

DCG@K = sum over relevant ranks j <= K of 1 / log2(j + 1)
NDCG@K = DCG@K / ideal_DCG@K
```

With one positive target, Recall@5 is binary: `1` if target rank is at most 5, otherwise `0`. NDCG@10 retains rank information:

| Target rank | NDCG@10 with one target |
|---:|---:|
| 1 | 1.0000 |
| 2 | 0.6309 |
| 5 | 0.3869 |
| 10 | 0.2891 |
| 11 or lower | 0.0000 |

With multiple positives, DCG gives credit to every clicked target in the top K and IDCG normalizes by the best possible ordering for the same number of positives. Recall measures coverage; NDCG measures both coverage and rank. Therefore Recall@5 can improve while NDCG@10 falls if more targets barely enter top 5 but the best-ranked targets move downward.

For next-5 rows, these metrics are computed independently inside each target block's impression and then averaged. For current next-1 rows, they are computed once over the current impression and its source-applicable target set.

### 2.3 How GRPO Uses the Reward

For one `(moment, intent)` prompt, the policy samples four queries. The frozen retriever scores all four, and GRPO uses their relative rewards to compute within-group advantages. A query above its group mean is reinforced; one below the group mean is suppressed.

Consequences:

- High absolute reward is not sufficient if all four rollouts receive nearly the same value.
- If all four outputs are semantically similar, the learning signal is weak even when mean reward is high.
- Actor policy-gradient loss is not supervised cross-entropy and is not expected to decline monotonically toward zero.
- Training sampled reward is measured on changing training rows and stochastic rollouts. It is not a generalization curve.
- Fixed validation uses fixed rows and greedy one-shot generation; this is the curve used for checkpoint selection.
- KL loss measures policy drift from the frozen reference/base model. Rising KL with falling validation NDCG is evidence of over-optimization, not proof by itself but an important diagnostic.

### 2.4 Reward Evolution and Behavioral Meaning

| Reward | Formula for a valid output | Dense below top K? | Main benefit | Main failure mode |
|---|---|---:|---|---|
| V1 semantic margin | `NDCG@10 + 0.1 * semantic + 0.02 * format` | Yes | Gives a gradient-like ordering when all targets rank below 10 | Broad profile prose can be semantically close without retrieving the clicked item |
| V2 rank percentile | `NDCG@10 + 0.1 * rank_percentile` | Yes | Directly rewards moving the target upward anywhere in its pool | Duplicates rank, including movement far below the useful cutoff |
| Current candidate-aware | `0.99 * (0.7*NDCG@10 + 0.3*pairwise_semantic) + 0.01*format` | Yes | Strongly compares clicked candidates against the hardest visible negatives | Semantic term can contribute up to about `0.297` even with NDCG zero |

#### V1 semantic margin

For every applicable target block, compute mean cosine to positive targets and mean cosine to the three highest-scoring non-target candidates. Average the block margins, then apply:

```text
semantic = sigmoid((positive_cosine - hard_negative_cosine) / 0.05)
```

Interpretation:

| Positive-minus-negative cosine | Semantic reward |
|---:|---:|
| `-0.05` | 0.269 |
| `0.00` | 0.500 |
| `+0.05` | 0.731 |
| `+0.10` | 0.881 |

The complete V1 range is approximately `0-1.12`. If NDCG is zero but semantic reward is `0.5` and format is valid, total reward is `0.07`. This prevents all-zero groups but can reward generic descriptions.

#### V2 rank percentile

For pool size `N` and target rank `r`:

```text
rank_percentile = (N - r) / (N - 1)
```

Rank 1 receives `1`; the final rank receives `0`. Multiple target ranks are averaged. For a pool of 50, rank 10 still has percentile `0.816`, while rank 40 has `0.204`. Their auxiliary contributions are `0.0816` and `0.0204`, respectively. This is dense and aligned with upward movement, but improvement at rank 40 does not improve Recall@10.

V2 intentionally sets separate semantic and format coefficients to zero. Format remains a gate: a parse failure gets total reward zero. Maximum valid reward is `1.1`.

#### Current pairwise semantic reward

Current next-1 reward compares every current positive target against each of the five highest-scoring current negatives:

```text
pairwise_semantic = mean_{positive p, hard negative n}
    sigmoid((cos(query, p) - cos(query, n)) / 0.05)
```

It differs from V1: V1 applies one sigmoid after averaging cosine margins; current reward applies a sigmoid to each positive-negative pair and then averages. The current version preserves more information when there are multiple positives or uneven hard negatives.

The final mixture is:

```text
source_reward = 0.7 * NDCG@10 + 0.3 * pairwise_semantic
total_reward  = 0.99 * source_reward + 0.01 * format_reward
```

Useful boundary cases:

| NDCG | Pairwise semantic | Format | Total reward |
|---:|---:|---:|---:|
| 1.0 | 1.0 | 1.0 | 1.0000 |
| 0.0 | 0.5 | 1.0 | 0.1585 |
| 0.0 | 1.0 | 1.0 | 0.3070 |
| any | any | invalid | 0.0000 |

This makes the reward much denser than NDCG alone, but also means total reward can rise without any clicked target entering top 10. Always log and select on the ranking component separately.

#### Format behavior

- Valid output requires the exact single key `"query"` with a non-empty string inside the first `<answer>...</answer>` block.
- Missing closing `</answer>` may be partially parsed, depending on parser version, and receives reduced format credit.
- Current hard cap is 220 whitespace-delimited tokens. Overlong queries are truncated for retrieval and receive format reward `0.5` before any partial-parse reduction.
- Invalid output gates the whole reward to zero; format is not merely a small penalty in that case.
- Length by itself never earns retrieval reward. Long filler is not desirable.

### 2.5 Dataset and Intent-Label Semantics

The four intent labels are **not native labels supplied by MIND**. MIND supplies impressions, candidate news, click labels, history, and news metadata. This project derives source labels heuristically for each clicked item.

The processed source is `MINDsmall_train`; the original MIND dev split is not used. Users from the train split are deterministically divided into internal train/validation/test partitions with seed `42` and approximate proportions `85% / 5% / 10%`. Consequently, these results are not directly comparable with the public MIND leaderboard AUC/MRR/NDCG numbers.

Current label definitions:

| Intent | A clicked news item is assigned to this source when... |
|---|---|
| Personalized | Its category is among the user's history top-3 categories |
| Exploratory | Its category is outside the user's history top-5 categories |
| Trending | It belongs to the top 5% of news by click count in the labeling window `[t-1h, t]` |
| Zeitgeist | It is less than 24 hours old and contains an entity bursting in the six hours before the current hour relative to a preceding 24-hour baseline; minimum current count `2`, burst ratio at least `3x` |

Important implications:

- Labels describe rule-based source membership, not an annotator's psychological explanation for why the user clicked.
- One clicked target can belong to multiple sources, especially Trending or Zeitgeist together with Personalized/Exploratory.
- Personalized and Exploratory are separated by category construction: top-3 versus outside top-5.
- If an impression has no clicked target for a source, that source is N/A and produces no current training row.
- Empty history makes Personalized/Exploratory source assignment unavailable rather than negative.
- For the current causal Zeitgeist artifact, `src/build_mind_causal_zeitgeist.py` overrides the older daily Zeitgeist target/context with an hourly causal construction. Other target columns come from the original target artifact.
- Trending target membership is computed in the reward-only label artifact. The text shown to the model is a separate hourly Trending context built from statistics available at the hour boundary; the model never sees current click labels.

Current full candidate-aware impression statistics:

| Statistic | Value |
|---|---:|
| Candidate pool mean | 36.78 |
| Candidate pool median | 24 |
| Candidate pool p90 | 91 |
| Candidate pool p99 | 165 |
| Candidate pool maximum | 299 |
| Impressions with 1 active source | 50,541 |
| Impressions with 2 active sources | 72,286 |
| Impressions with 3 active sources | 24,411 |
| Impressions with all 4 sources | 4,020 |
| Impressions skipped because no clicked item had any source label | 5,707 |

Source-label code and artifacts:

| Function | Path |
|---|---|
| Personalized/Exploratory/Trending and original Zeitgeist labels | `src/build_targets.py` |
| Hourly causal Zeitgeist context and label override | `src/build_mind_causal_zeitgeist.py` |
| Label configuration | `config.yaml` |
| Current target artifact | `data/processed/targets_causal_zeitgeist.parquet` |
| Current dataset statistics | `data/processed/mind_candidate_aware_intent_next1/stats.json` |

## 3. Scheme 1: Original Semantic V3

### Takeaway

This was the first successful semantic-retrieval proof of concept. It improved over its base model, but its Trending/Zeitgeist construction leaks or mismatches future temporal information and its intent data are naturally imbalanced.

### Input and prompt

- One shared system style with an intent-specific objective.
- All intents receive history, current session, Trending context, and Zeitgeist context.
- Natural-language retrieval description, target length `100-250` tokens.
- The prompt's old good-style example uses percentage/facet language.
- Candidate list is hidden.

### Target and pool

- For every intent, targets are intent-matched clicked events at positions `0,1,2,3,4`.
- Each target is ranked only against the candidate pool of its originating impression.

### Reward V1

For a valid query:

```text
R = NDCG@10 + 0.1 * semantic_reward + 0.02 * format_reward
```

```text
semantic_reward = sigmoid(
    (mean_positive_cosine - mean_top3_hard_negative_cosine) / 0.05
)
```

- Invalid parse: total reward `0`.
- Minimum requested query length: `100` tokens.
- Hard cap: `250` tokens; overlong text is truncated for retrieval and receives a format reduction.
- GRPO within-group advantage standard-deviation normalization is enabled.

### Data and training

| Item | Value |
|---|---|
| Train data | `data/processed/mind_semantic_grpo_v3` |
| Train rows | `354,068` |
| Distribution | Natural source distribution, shuffled |
| Train batch | `64` |
| Rollouts per prompt | `4` |
| Learning rate | `5e-7` |
| KL coefficient | `0.01` |
| Max prompt / response | `3072 / 384` |
| Rollout TP | `2` |
| GPUs | `8` |
| Experiment | `mind_semantic_qwen3_4b_ndcg10_v3` |
| Selected checkpoint | `checkpoints/grpo_mind_semantic_qwen3_4b_ndcg10_v3/global_step_375` |

The log later reached step 387 and then ended during a restart/error path. Step 375 is the retained evaluation checkpoint.

### Results

Common test-256, greedy decoding:

| Intent | NDCG@10 | Recall@5 |
|---|---:|---:|
| Personalized | 0.3240 | 0.3888 |
| Exploratory | 0.2621 | 0.3151 |
| Trending | 0.4474 | 0.5469 |
| Zeitgeist | 0.4771 | 0.5781 |
| **Macro** | **0.3776** | **0.4572** |

Additional macro metrics: Recall@10 `0.6258`, parse success `1.0000`, average query length `126.1` tokens. Recommended sampling gave NDCG@10 `0.3652`, Recall@5 `0.4328`, Recall@10 `0.6307`.

On the earlier fixed validation set, which is not the later common test, base-to-step375 improved NDCG@10 from `0.3059` to `0.3796` and Recall@5 from `0.3577` to `0.4543`.

### Code map

| Function | Path |
|---|---|
| Prompt | `src/mind_semantic_prompt.py` |
| Reward and parser | `src/compute_mind_semantic_reward.py` |
| Data construction | `src/prepare_mind_semantic_grpo_data.py` |
| Launcher | `scripts/run_mind_semantic_grpo.sh` |
| veRL entry wrapper | `src/run_mind_semantic_grpo_verl.sh` |
| Common-test evaluator | `scripts/eval_mind_semantic_qwen.py` |

### Main problems

- Trending/Zeitgeist receive context that is not strictly valid for every future target at positions 1-4.
- Shared context blocks make source-specific behavior less identifiable.
- Natural intent frequency is very imbalanced, especially Zeitgeist.
- The semantic term can reward broad profile-like prose even when useful top-K ranking does not improve.

## 4. Scheme 2: Intent-Causal V1

### Takeaway

This version fixed the causal/context definition and separated intent instructions. It did not improve aggregate retrieval, showing that correcting leakage alone does not fix reward geometry or data imbalance.

### Input and prompt

Each intent has its own system prompt and objective:

| Intent | Visible context |
|---|---|
| Personalized | Long-term history + current session; no dynamic context |
| Exploratory | Long-term history + current session; no dynamic context |
| Trending | History/session + current pre-impression Trending context |
| Zeitgeist | History/session + causal burst context from the preceding six hours, ending before the current hour |

The candidate list remains hidden.

### Target horizon

| Intent | Target clicks |
|---|---|
| Personalized | positions `0-4` |
| Exploratory | positions `0-4` |
| Trending | current click, position `0` |
| Zeitgeist | current click, position `0` |

### Reward

Same Reward V1 as Semantic V3:

```text
R = NDCG@10 + 0.1 * semantic_reward + 0.02 * format_reward
```

with top-3 hard negatives and semantic temperature `0.05`.

### Data and training

| Item | Value |
|---|---|
| Data | `data/processed/mind_semantic_grpo_intent_retrieval_causal` |
| Train rows | `278,504` |
| Personalized | `105,318` |
| Exploratory | `81,780` |
| Trending | `74,509` |
| Zeitgeist | `16,897` |
| Validation rows | `16,123` |
| Test rows | `32,330` |
| Split constraint | Users are disjoint |
| Batch / rollout | `64 / 4` |
| Advantage std normalization | Enabled |
| Experiment | `mind_semantic_qwen3_4b_intent_causal_400step` |
| Last checkpoint | `checkpoints/grpo_mind_semantic_qwen3_4b_intent_causal_400step/global_step_350` |

Training was stopped after step 351.

### Results

Common test-256, greedy decoding:

| Intent | NDCG@10 | Recall@5 |
|---|---:|---:|
| Personalized | 0.3209 | 0.3289 |
| Exploratory | 0.2423 | 0.3073 |
| Trending | 0.4507 | 0.5469 |
| Zeitgeist | 0.4890 | 0.6250 |
| **Macro** | **0.3757** | **0.4520** |

Additional macro metrics: Recall@10 `0.6193`, parse success `1.0000`, average query length `150.5`. Recommended sampling gave NDCG@10 `0.3726`, Recall@5 `0.4540`, Recall@10 `0.6141`.

### Code map

| Function | Path |
|---|---|
| Intent-specific prompts | `src/mind_intent_retrieval_prompt.py` |
| Reward and parser | `src/compute_mind_semantic_reward.py` |
| Causal data construction | `src/prepare_mind_semantic_grpo_data.py` |
| Top-level launcher | `scripts/run_mind_semantic_grpo_intent_causal.sh` |
| Shared B2 launcher | `scripts/run_mind_semantic_grpo_b2.sh` |

### Main problems

- Source counts remain strongly imbalanced.
- Trending and Zeitgeist became causally valid but harder.
- Reward still mixes sparse top-K NDCG with a broad semantic term.
- The result is essentially tied with V3 rather than clearly better.

## 5. Scheme 3: Balanced-Reward V2

### Takeaway

This is the strongest completed candidate-blind checkpoint on the common test. It improved aggregate NDCG, especially Exploratory/Trending/Zeitgeist, but Personalized regressed. It is not a clean single-variable reward ablation because balance, row order, reward, and advantage normalization all changed together.

### Prompt, input, and targets

Same intent-causal prompt, context isolation, and target horizon as Scheme 2.

### Reward V2

For a valid query:

```text
R = NDCG@10 + 0.1 * rank_percentile
```

```text
rank_percentile = 1 - (target_rank - 1) / (candidate_pool_size - 1)
```

The percentile is averaged across target blocks. Invalid JSON receives `0`.

Important configuration changes:

- `lambda_semantic=0`
- `lambda_format=0`
- `algorithm.norm_adv_by_std_in_grpo=False`

The percentile gives a denser signal than top-K NDCG, but it partly duplicates rank and rewards movement even below the useful retrieval cutoff.

### Balanced manifest

| Item | Value |
|---|---|
| Data | `data/processed/mind_semantic_intent_causal_balanced_400` |
| Total train rows | `25,600` |
| Rows per intent | `6,400` |
| Sampling | Deterministic, no replacement |
| Batch | `64`, exactly `16` rows per intent |
| Fixed validation | `data/processed/mind_semantic_intent_retrieval_causal_eval_256.parquet` |
| Validation balance | `64` rows per intent |

Manifest integrity:

```text
train parquet sha256:
a7734c6c157fa025ebde4db4349e7f6746d193f757970864e95b56508746faf7

manifest sha256:
5a8247753e61c76dffb2af472b6bc341ccb12c90eae94f3ae1dc3618476fe798
```

### Training

| Item | Value |
|---|---|
| Experiment | `mind_semantic_qwen3_4b_intent_causal_reward_v2_400step` |
| Retained checkpoints | `global_step_125`, `global_step_375` |
| Last completed training step | `376` |

### Results

Common test-256, greedy decoding:

| Checkpoint | NDCG@10 | Recall@5 | Recall@10 | Parse success |
|---|---:|---:|---:|---:|
| Step 125 | 0.3836 | 0.4659 | 0.6370 | 0.9922 |
| **Step 375** | **0.3947** | **0.4844** | **0.6470** | **1.0000** |

Step 375 by intent:

| Intent | NDCG@10 | Recall@5 |
|---|---:|---:|
| Personalized | 0.2943 | 0.3544 |
| Exploratory | 0.3073 | 0.3958 |
| Trending | 0.4867 | 0.6250 |
| Zeitgeist | 0.4906 | 0.5625 |

Step 375 average query length was `138.8`. Recommended sampling gave NDCG@10 `0.3898`, Recall@5 `0.4699`, Recall@10 `0.6361`.

For context, external Sonnet on the same older protocol scored NDCG@10 `0.3904`, Recall@5 `0.4774`, Recall@10 `0.6719`.

### Code map

| Function | Path |
|---|---|
| Prompt | `src/mind_intent_retrieval_prompt.py` |
| Reward and parser | `src/compute_mind_semantic_reward.py` |
| Balanced manifest builder | `src/build_mind_balanced_grpo_manifest.py` |
| Launcher | `scripts/run_mind_semantic_grpo_intent_causal_reward_v2.sh` |
| Shared B2 launcher | `scripts/run_mind_semantic_grpo_b2.sh` |
| Common test report | `reports/mind_three_version_test256/comparison.md` |

### Main problems

- Personalized drops below both V3 and V1.
- The experiment changes too many variables to attribute the gain solely to reward V2.
- The candidate-blind task remains difficult because the query must predict unseen impression content.

### Cross-Version Training Trend

| Run | Evidence during training | Held-out/checkpoint evidence | Safe conclusion |
|---|---|---|---|
| Semantic V3 | 20-step mean sampled reward about `0.378 -> 0.441` | Original fixed-val NDCG `0.3059 -> 0.3796`; Recall@5 `0.3577 -> 0.4543` | Clear proof that the policy learned more than formatting |
| Intent-causal V1 | No monotonic trend should be claimed from the available summary | Common-test final NDCG `0.3757`, essentially V3's `0.3776` | Causal prompt change did not produce an aggregate gain |
| Balanced-reward V2 | Sampled reward uses a different numerical scale from V1, so raw curves are not cross-comparable | Common-test step 125 to 375: NDCG `0.3836 -> 0.3947`, Recall@5 `0.4659 -> 0.4844` | Later training improved macro retrieval on this run |
| Candidate-aware next-1 | Training sampled reward is noisy across changing batches | Fixed-val NDCG peaks at step 30 then falls below base at step 130 | Early learning followed by instability/intent interference |

For V2, aggregate improvement hides an intent tradeoff:

| Intent | Step 125 NDCG@10 | Step 375 NDCG@10 | Change |
|---|---:|---:|---:|
| Personalized | 0.3150 | 0.2943 | -0.0207 |
| Exploratory | 0.2720 | 0.3073 | +0.0353 |
| Trending | 0.4860 | 0.4867 | +0.0007 |
| Zeitgeist | 0.4616 | 0.4906 | +0.0290 |

Thus “reward went up” cannot be summarized as every intent improving. The shared model can reallocate capacity or gradient influence across intents even with perfectly balanced row counts.

## 6. Current Scheme: Candidate-Aware, Per-Intent, Next-1

### Takeaway

This is the current intended protocol. It matches the MIND impression setting more closely by showing current candidate news content while preserving query generation as the policy action. Early validation improves, but the gain is not stable: the best NDCG is at step 30 and performance falls below base by step 130.

### Input

Each row contains:

- Up to 15 older clicked news items.
- The last 3 session clicks before the current impression.
- Causal Trending and Zeitgeist context.
- Every candidate in the **current impression only**.
- Candidate display numbers are shuffled and local to the prompt.
- Candidate text contains category, subcategory, title, and adaptively included abstract/entities.
- No click labels and no original news IDs are exposed.

Training and inference are both next-1/current-impression. No future impression or future click is included.

No LLM-generated profile summary is included. `behavior.history` is split deterministically into the last three clicks as current session and up to 15 preceding clicks as long-term history.

Candidate rendering is adaptive to pool size:

| Pool size | Candidate fields shown |
|---:|---|
| `<=60` | category, subcategory, title, up to 120 abstract characters, up to 2 entities |
| `61-120` | category, subcategory, title, up to 40 abstract characters, up to 1 entity |
| `>120` | category and title only |

Candidate order is deterministically shuffled using seed `42 + impression_id`. The displayed numbers are prompt-local reading aids and have no stable meaning.

### Actual current prompt shape

All four rows see the same input fields, including both dynamic context blocks. The system prompt and `[INTENT OBJECTIVE]` differ by source:

```text
SYSTEM:
You generate an internal retrieval description for <intent> news recommendation.
...
Generate a retrieval description, not candidate ids and not a direct ranking.
Return only one valid JSON object inside <answer> tags.

USER:
[INTENT]
<Personalized | Exploratory | Trending | Zeitgeist>

[INTENT OBJECTIVE]
<source-specific objective>

[LONG-TERM CLICK HISTORY]
<up to 15 older clicked-news metadata records>

[CURRENT SESSION]
<last 3 clicks before this impression>

[TRENDING CONTEXT]
<hourly context available before this impression, or none>

[ZEITGEIST CONTEXT]
<causal hourly burst context, or none>

[CURRENT IMPRESSION CANDIDATES]
<all shuffled candidate news text, without labels or IDs>

[RETRIEVAL DESCRIPTION REQUIREMENTS]
<100-200 tokens normally; maximum 220; one to three candidate-supported themes>

[OUTPUT]
<answer>
{"query": "one intent-specific natural-language retrieval description"}
</answer>
```

The desired query describes **news content to retrieve**, not the user's personality. The prompt explicitly forbids percentages, bullet lists, Boolean syntax, candidate numbers/IDs, scores, rankings, rationales, and unsupported facts. It also forbids summarizing the full candidate list.

The exact source of truth is `src/mind_candidate_aware_intent_prompt.py`; do not reconstruct the prompt from this abbreviated handoff block when running an experiment.

### Rollout granularity

The four intents must remain separate:

```text
(impression, Personalized) -> n=4 completions -> Personalized reward group
(impression, Exploratory)  -> n=4 completions -> Exploratory reward group
(impression, Trending)     -> n=4 completions -> Trending reward group
(impression, Zeitgeist)    -> n=4 completions -> Zeitgeist reward group
```

One policy is updated from all rows. If the current clicked target does not belong to an intent, that `(impression, intent)` is N/A and no training row is emitted. A clicked article may carry multiple source labels and therefore create multiple intent rows.

### Intent prompts

Each source has a different system prompt/objective:

| Intent | Required behavior |
|---|---|
| Personalized | Describe stable interests that distinguish likely clicked candidates from the other current candidates |
| Exploratory | Describe plausible adjacent interests outside dominant historical interests, grounded in current candidates |
| Trending | Focus on broadly popular current candidate events relevant to this user |
| Zeitgeist | Focus on burst/emerging candidate events or entities relevant now |

Expected output length is `100-200` tokens; hard cap is `220` tokens.

### Current reward

For the applicable source:

```text
R_source = 0.7 * NDCG@10 + 0.3 * pairwise_semantic
R_total  = 0.99 * R_source + 0.01 * format_reward
```

Pairwise semantic reward:

```text
pairwise_semantic = mean over positives p and top-5 hard negatives n of
    sigmoid((cos(query, p) - cos(query, n)) / 0.05)
```

Rules:

- Exact valid `<answer>{"query": "..."}</answer>`: format reward `1`.
- Invalid/missing/non-string/empty query: total reward `0`.
- Over `220` tokens: truncate for retrieval and reduce format reward.
- There is no source-collapse penalty because each intent is a separate generated sequence.
- There is no union reward during training. Four-query union retrieval should be an offline evaluation metric only.

### Data

Full source-specific rows:

| Split | Personalized | Exploratory | Trending | Zeitgeist | Total |
|---|---:|---:|---:|---:|---:|
| Train | 82,660 | 52,971 | 84,500 | 21,934 | 242,065 |
| Validation | 4,835 | 3,042 | 4,924 | 1,312 | 14,113 |
| Test | 9,558 | 6,235 | 9,821 | 2,634 | 28,248 |

Balanced 400-step manifest:

| Item | Value |
|---|---|
| Directory | `data/processed/mind_candidate_aware_intent_next1_balanced_400` |
| Train rows | `12,800`, exactly `3,200` per intent |
| Batch | `32`, exactly `8` rows per intent |
| Fixed online validation | `128`, exactly `32` rows per intent |

Manifest integrity:

```text
train parquet sha256:
73267af2c9bd53ff8a847713dda79a8d68a7fdbb1285350f1ed1c8cfba5c8a4a

validation sha256:
2e111250404093a97eee50db5dea7f8d6e371449c2f974ec3a6f81043e9b9614

manifest sha256:
1cd141b4235259121e01c0417029ef9b3e509eacdb94ddc5ba13959bb02e484a
```

### Training configuration

| Item | Value |
|---|---|
| Environment | `verl_old` with `/home/ubuntu/verl` |
| Experiment | `mind_candidate_aware_intent_next1_v1_400step` |
| Batch / rollouts | `32 / 4` |
| Rollout sampling | temperature `0.7`, top-p `0.8`, top-k `20` |
| Actual repetition penalty | `1.0` |
| Online validation | Greedy, one completion per row |
| Prompt / response lengths | `9216 / 384` |
| Model length | `9600` |
| Learning rate | `5e-7` |
| KL coefficient | `0.01` |
| Save / validation interval | `25 / 10` steps |
| Planned steps | `400` |
| Latest checkpoint | `checkpoints/mind_candidate_aware_intent_next1_v1_400step/global_step_125` |
| Last logged validation | step `130` |
| Last logged training update | step `137` |

`actor_rollout_ref.rollout.repetition_penalty` is effectively `1.0` in this veRL/vLLM v1 path even if an older launcher displays `1.05`; vLLM v1 hard-codes the used value in this integration.

### Base and training results

Fixed balanced validation, base model:

| Intent | NDCG@10 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| Personalized | 0.3213 | 0.3594 | 0.5625 |
| Exploratory | 0.1477 | 0.1875 | 0.2656 |
| Trending | 0.4511 | 0.6094 | 0.7188 |
| Zeitgeist | 0.4428 | 0.5469 | 0.7188 |
| **Macro** | **0.3407** | **0.4258** | **0.5664** |

Observed online validation summary:

| Point | Macro mixed reward | Macro NDCG@10 | Recall@5 | Interpretation |
|---|---:|---:|---:|---|
| Base | about 0.3340 | 0.3407 | 0.4258 | Zero-shot reference |
| Best NDCG, step 30 | not the best mixed reward | **0.3682** | see live plot/log | `+8.1%` NDCG over base |
| Best mixed reward, step 80 | **0.3586** | lower than step-30 best | see live plot/log | `+7.4%` mixed reward over base |
| Latest validation, step 130 | **0.3303** | **0.3298** | **0.4473** | NDCG/reward below base; Recall@5 still above base |

At step 130, actor KL loss was approximately `0.1403`. Parse success remained effectively `1.0`. The pattern is early improvement followed by over-optimization/instability, not stable monotonic learning. Trending generally improves; Personalized and Exploratory are volatile; Zeitgeist is also unstable.

Step-130 fixed-validation output diagnostics:

| Intent | Mean query tokens | Semantic reward | Parse success |
|---|---:|---:|---:|
| Personalized | 96.3 | 0.2664 | 1.0000 |
| Exploratory | 86.1 | 0.1275 | 1.0000 |
| Trending | 99.4 | 0.4486 | 1.0000 |
| Zeitgeist | 102.8 | 0.3926 | 1.0000 |

The prompt says “normally 100-200 tokens,” but the current parser only enforces the 220-token upper bound. It does not penalize a query below 100 tokens. Therefore the shorter Personalized/Exploratory means are expected under the implemented reward and should not be reported as format failures.

Full fixed-validation trajectory:

| Step | Mixed reward | NDCG@10 | Recall@5 | Relative interpretation |
|---:|---:|---:|---:|---|
| 0 | 0.3340 | 0.3407 | 0.4258 | Base model |
| 10 | 0.3487 | 0.3604 | 0.4238 | NDCG improves; Recall@5 flat |
| 20 | 0.3506 | 0.3613 | 0.4121 | NDCG holds; Recall@5 falls |
| 30 | 0.3578 | **0.3682** | 0.4512 | Best NDCG |
| 40 | 0.3385 | 0.3460 | 0.4473 | Most early gain lost |
| 50 | 0.3369 | 0.3409 | 0.4453 | Approximately base NDCG |
| 60 | 0.3542 | 0.3616 | 0.4395 | Second recovery |
| 70 | 0.3482 | 0.3558 | 0.4395 | Moderate gain |
| 80 | **0.3586** | 0.3644 | **0.4746** | Best mixed reward and Recall@5 |
| 90 | 0.3303 | 0.3341 | 0.4414 | Falls below base reward/NDCG |
| 100 | 0.3395 | 0.3489 | 0.4030 | NDCG recovers; Recall@5 weak |
| 110 | 0.3318 | 0.3397 | 0.4303 | Near base |
| 120 | 0.3426 | 0.3484 | 0.4512 | Small recovery |
| 130 | 0.3303 | 0.3298 | 0.4473 | NDCG below base |

Per-intent NDCG explains the macro movement:

| Step | Personalized | Exploratory | Trending | Zeitgeist |
|---:|---:|---:|---:|---:|
| 0 | 0.3213 | 0.1477 | 0.4511 | 0.4428 |
| 30 | **0.3751** | 0.1956 | 0.4975 | 0.4046 |
| 80 | 0.3557 | 0.1451 | 0.4863 | **0.4707** |
| 130 | 0.2577 | 0.1336 | 0.4922 | 0.4358 |

The early macro gain at step 30 comes from Personalized, Exploratory, and Trending, while Zeitgeist drops. By step 80, Trending and Zeitgeist are strong, Personalized remains above base, but Exploratory returns to base. By step 130, Trending is still above base but Personalized has collapsed enough to pull macro NDCG below base. Equal row counts do not prevent interference inside the shared policy.

Recall@5 and NDCG choose different best steps because they answer different questions. Step 80 retrieves more clicked items inside top 5, but step 30 places relevant items better across the normalized top-10 ranking. The project currently declares NDCG@10 as the primary reward/evaluation metric, so step 30-era checkpoints should be preferred unless the objective is explicitly changed to Recall@5.

There is no exact step-30 checkpoint because checkpoints are saved every 25 steps. Available checkpoints are 25, 50, 75, 100, and 125. Step 25 is the nearest recoverable state to the best observed NDCG; step 75 is nearest to the best mixed-reward/Recall@5 validation at step 80. Both must be evaluated rather than assuming the nearest checkpoint reproduces the intervening validation point.

There is no final natural-distribution test result and no four-query union evaluation for this protocol yet.

### Current process state

- Tmux session exists: `mind_candidate_intent_next1_0717`.
- The Python task process is gone; the pane has returned to `zsh` after the pipeline.
- Last fixed validation is step 130; structured training metrics continue through step 137.
- No `Traceback`, `ERROR`, or explicit kill message appears in the captured stdout log.
- Do not describe this job as currently running.
- Resume from step 125 only after checking disk/GPU/service state and deciding whether continuing past the early optimum is useful.

### Code map

| Function | Path |
|---|---|
| Four intent prompts | `src/mind_candidate_aware_intent_prompt.py` |
| Reward, parser, embedding calls | `src/compute_mind_candidate_aware_intent_reward.py` |
| Data and candidate prompt construction | `src/prepare_mind_candidate_aware_grpo_data.py` |
| Training launcher | `scripts/run_mind_candidate_aware_intent_grpo.sh` |
| Detailed protocol/report | `reports/mind_candidate_aware_intent_next1_0717.md` |
| Live-curve plotter | `scripts/plot_mind_candidate_aware_intent_next1.py` |
| Latest figure | `reports/figures/mind_candidate_aware_intent_next1_live.png` |
| Stdout log | `logs/grpo_mind_candidate_aware/stdout/mind_candidate_aware_intent_next1_v1_400step.log` |
| Rollout dumps | `logs/grpo_mind_candidate_aware/rollouts/mind_candidate_aware_intent_next1_v1_400step/` |

## 7. Invalid Intermediate Version: Do Not Resume

An intermediate candidate-aware implementation generated all four queries in one response and assigned one aggregate reward/advantage to that sequence. It was stopped because credit assignment was wrong for the requested design.

### Invalid joint output and reward

One sequence contained four flat query strings. Reward was:

```text
R_s = 0.7 * NDCG_s + 0.3 * semantic_s
R_total = 0.9 * mean_s(R_s)
          + 0.1 * union_NDCG
          + 0.01 * format
          - 0.02 * collapse_penalty
```

Even though source-level metrics were computed, GRPO received one sequence-level advantage. A strong Trending query could therefore reinforce a bad Personalized query in the same response. This violates the required separate-intent rollout design.

| Item | Path/value |
|---|---|
| Prompt | `src/mind_candidate_aware_prompt.py` |
| Reward | `src/compute_mind_candidate_aware_reward.py` |
| Data | `data/processed/mind_candidate_aware_multiintent` |
| Launcher | `scripts/run_mind_candidate_aware_grpo.sh` |
| Experiment | `mind_candidate_aware_qwen3_4b_mix_v1_400step` |
| Retained checkpoint | step 25 |
| Last log | step 35 |

Keep these files only as historical evidence. Do not use this launcher for the current protocol.

## 8. What Is and Is Not Comparable

### Valid direct comparison

The following were evaluated on the same common test data and evaluator:

- Semantic V3 step 375
- Intent-causal V1 step 350
- Balanced-reward V2 steps 125 and 375
- Sonnet result recorded under the old candidate-blind protocol

Artifacts:

| Item | Path |
|---|---|
| Common test data | `data/processed/mind_semantic_common_test_256` |
| Test builder | `scripts/build_mind_common_test256.py` |
| Qwen evaluator | `scripts/eval_mind_semantic_qwen.py` |
| Comparison report | `reports/mind_three_version_test256/comparison.md` |
| Per-run outputs | `reports/mind_three_version_test256/` |

### Invalid direct comparison

Do not put current candidate-aware next-1 numbers in the same ranking table as the three previous schemes without a clear protocol break. It differs in:

- Candidate content visibility.
- Next-1 rather than mixed next-5 horizon.
- Different fixed validation rows.
- Different source applicability and row construction.
- Different reward function.

## 9. Known Traps

1. **Separate rows, shared model:** four intent rollouts are separate reward groups, but all update the same policy. Do not create four independent policy models unless explicitly requested.
2. **N/A is not zero:** when no current clicked target belongs to an intent, omit that intent row. Do not train it with zero retrieval reward.
3. **Candidate-aware does not mean item-ID output:** current candidates are visible as text, but the output remains a retrieval description.
4. **No future impressions:** current protocol is next-1 for both training and evaluation.
5. **Displayed candidate numbers are not stable IDs:** never reward a model for copying them.
6. **Training reward is not evaluation:** sampled rollout reward can rise while greedy fixed-validation NDCG falls.
7. **Best checkpoint is early:** current evidence favors step 25/30-era behavior, not blindly continuing from step 125 to 400.
8. **Repetition penalty:** actual current rollout value is `1.0`, despite historical configs that requested `1.05`.
9. **Dirty workspace:** do not reset or revert unrelated changes. Inspect `git status` before edits.
10. **Eight-GPU contention:** the embedding service and GRPO topology must be checked before launching another full job.
11. **Stale path in old builders:** `src/build_targets.py` and `src/build_context.py` still contain `/Users/jcliang/Desktop/Project`. Do not rerun them unchanged on this Ubuntu machine. Current processed artifacts already exist; fix paths deliberately if regeneration is required.
12. **Heuristic source labels:** four-intent scores measure performance against the project's rule-derived labels, not native MIND intent annotations.
13. **Small fixed validation:** current online validation has only 32 rows per intent. Differences of a few points can be high variance; final claims require natural held-out evaluation and confidence intervals.
14. **Candidate-aware conceptual boundary:** because the model reads candidate text, it may behave as an indirect semantic reranker even though its action is a query. Claims should focus on learned intent-specific retrieval representations and must compare against direct cosine/reranking baselines.
15. **Query/document rendering differs:** the candidate prompt adaptively shortens candidate text, while the frozen document embedding cache uses category, subcategory, title, up to 1,200 abstract characters, and entity labels. This is intentional but must remain stable across comparisons.
16. **No lower-length enforcement in current reward:** `100-200` is prompt guidance only. `src/compute_mind_candidate_aware_intent_reward.py` enforces the 220-token cap but has no too-short penalty.
17. **Best validation step was not checkpointed:** step 30 is the online NDCG maximum, but only step 25 and step 50 exist around it.

## 10. Recommended Next Work for Claude

1. Reconstruct and evaluate current checkpoints `25`, `50`, `75`, `100`, and `125` on exactly the same fixed 128-row validation set. Select by fixed-validation macro NDCG, not training batch reward.
2. Build a natural-distribution candidate-aware test evaluator before claiming a final result. Report per-intent NDCG@10, Recall@5, Recall@10, parse success, query length, and candidate pool size.
3. Add an offline four-query union metric by grouping the four applicable intent queries for an impression. Do not add union reward back into a joint generation.
4. Inspect whether early-step gains are statistically robust with bootstrap confidence intervals over impressions.
5. Diagnose post-step-80 degradation with checkpoint-level KL, query length, positive/hard-negative cosine, and per-intent metrics. The current evidence supports early stopping; it does not yet justify a specific hyperparameter fix.
6. If retraining, change one variable at a time. Candidate V2 experiments should separately test lower learning rate, stronger KL, and reward-weight changes rather than combining them.
7. Preserve all dataset hashes and row indices so a resumed or ablation run uses exactly the same samples.

## 11. Monitoring and Recovery Commands

Check the pane and process state:

```bash
tmux list-panes -t mind_candidate_intent_next1_0717 \
  -F '#{pane_pid} #{pane_dead} #{pane_current_command} #{pane_start_command}'
```

Inspect latest training/validation record:

```bash
tail -n 200 \
  logs/grpo_mind_candidate_aware/stdout/mind_candidate_aware_intent_next1_v1_400step.log
```

Search for a recorded failure:

```bash
rg -n 'Traceback|ERROR|Error|Killed|SIG|Exception|failed' \
  logs/grpo_mind_candidate_aware/stdout/mind_candidate_aware_intent_next1_v1_400step.log
```

Regenerate the live plot:

```bash
conda run -n plot python \
  scripts/plot_mind_candidate_aware_intent_next1.py
```

The current launcher supports automatic checkpoint discovery/resume, but do not relaunch until GPU and embedding-service state are verified and the desired stopping criterion is decided.

## 12. Repository and Runtime Snapshot

| Item | Snapshot value |
|---|---|
| Git branch | `main` |
| Current base commit | `ff86463` |
| Worktree | Heavily dirty, with staged, modified, and untracked experiment artifacts |
| Free disk | About `5.7 TB` |
| Current candidate-aware checkpoint footprint | About `279 GB` |
| Policy environment | `/home/ubuntu/miniconda3/envs/verl_old` |
| veRL source | `/home/ubuntu/verl` |
| Embedding endpoint | `http://127.0.0.1:8001/v1/embeddings` |
| Embedding tmux | `gemma_embed` (misleading historical name; it serves Qwen, not Gemma) |

The embedding service is currently alive and was launched as one TP=8 pooling server shared across all eight GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
/home/ubuntu/miniconda3/envs/verl_old/bin/vllm serve \
  Qwen/Qwen3-Embedding-4B \
  --runner pooling \
  --task embed \
  --tensor-parallel-size 8 \
  --dtype bfloat16 \
  --max-model-len 512 \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.10 \
  --served-model-name Qwen/Qwen3-Embedding-4B \
  --host 127.0.0.1 \
  --port 8001
```

GRPO also uses all eight GPUs. FSDP spans eight ranks; rollout TP is 2, producing four TP=2 rollout replicas. The embedding service co-resides at low reserved utilization. Reward computation uses eight workers that send batched query-embedding requests over HTTP. Reference-model parameter offload is enabled.

The offline news cache is `data/processed/mind_qwen3_embedding_4b`:

| Cache field | Value |
|---|---|
| News rows | 65,238 |
| Dimension | 2,560 |
| Dtype | FP16 |
| Normalization | L2 normalized |
| Document fields | category, subcategory, title, abstract, entity labels |
| Maximum abstract characters | 1,200 |
| Size | About 321 MB |

Only the query side receives the Qwen retrieval instruction:

```text
Instruct: Given a natural-language description of a user's intent-specific news preference, retrieve the news articles they are most likely to click.
Query: <generated query>
```

Documents are embedded without that query instruction. Cosine ranking is implemented as a dot product between normalized query and document embeddings.

The launcher exports `HF_HUB_OFFLINE=1`; required policy and embedding models must already be in the local Hugging Face cache. Do not upgrade the environment or reinstall vLLM/Transformers as part of an ordinary analysis task.

## 13. Claim Status

### Supported by current evidence

- Direct GRPO without SFT can improve frozen-retriever query performance on fixed MIND-derived evaluation data.
- Separate per-intent rollout groups avoid the obvious joint-response credit-assignment error.
- Intent balancing plus the V2 training package produced the strongest completed candidate-blind macro result.
- Candidate-aware next-1 training can improve fixed-validation NDCG early in training.

### Not yet supported

- Candidate-aware next-1 provides stable improvement through 400 steps.
- The current checkpoint improves the full natural test distribution.
- Four generated queries improve union retrieval for the same impression.
- The current query interface outperforms a direct candidate reranker with the same visible information.
- Rank percentile alone caused V2's gain.
- The learned outputs represent genuine human intent categories rather than the target-label heuristics.

### Primary unresolved scientific questions

1. Can the candidate-aware query bottleneck outperform simple candidate embeddings or direct reranking while remaining interpretable and reusable?
2. How should the shared policy prevent Personalized degradation while improving the other three intents?
3. Can a denser reward preserve early NDCG gains without rewarding generic semantic similarity?
4. Do reconstructed four-query outputs cover more clicked news than one generic query under the same final top-K budget?
