# MIND Candidate-Aware Per-Intent Next-1 GRPO

> **⭐ MAIN MODEL = v5 (2026-07-19).** Full spec: `reports/mind_v5_main_model_spec.md`.
> v5 = unified "signal×user" objectives (Trending/Zeitgeist now use history/session to pick which
> popular/breaking story the reader clicks) + history_cap 50 (was 15) + 12288-token window.
>
> **Test set (512/intent balanced, seed 42, dense NDCG@10):**
>
> | intent | v3 | **v5 (main)** | Δ |
> |---|---|---|---|
> | Personalized | 0.369 | 0.371 | +0.002 |
> | Exploratory | 0.377 | **0.401** | +0.024 |
> | Trending | 0.465 | 0.475 | +0.010 |
> | Zeitgeist | 0.387 | **0.467** | **+0.080** |
> | **MACRO (bal)** | 0.399 | **0.429** | **+0.030** |
> | NDCG (nat-freq wtd) | 0.412 | 0.427 | +0.015 |
>
> Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_session_v5_400step/global_step_400/actor/merged_hf`.
> The sections below describe the earlier per-intent design; see the v5 spec for current details.

## Decision

Training and inference both predict only the current impression (`next-1`). No future impression or future click is
included. Four intents use one shared policy but separate prompts, rollout groups, targets, and rewards.

The previous joint four-query run is invalid for policy comparison because one aggregate sequence reward mixed
credit across intents. Its artifacts remain available as a failed design record.

## Pipeline

```text
(current impression, intent)
+ long-term history (up to 15 older clicks)
+ current session (last 3 clicks before the impression)
+ causal Trending and Zeitgeist context
+ every current-impression candidate (no click labels or real IDs)
-> intent-specific system prompt
-> Qwen3-4B-Instruct generates one retrieval description
-> Qwen3-Embedding-4B cosine-ranks the current impression
-> current clicked target(s) tagged with this intent provide reward
```

An impression with applicable targets in multiple intents is split into multiple rows. If an intent has no target in
the current impression, that `(impression, intent)` is `N/A`: no training row is created and no zero reward is added.
A clicked target may carry multiple intent tags and therefore supervise multiple intent-specific rows.

Each response has one query:

```json
<answer>
{"query": "one intent-specific natural-language retrieval description"}
</answer>
```

## Intent Prompts

| Intent | System objective |
|---|---|
| Personalized | Rank current candidates matching stable, repeatedly demonstrated interests |
| Exploratory | Rank one adjacent or emerging candidate-supported direction beyond the dominant history |
| Trending | Rank current popular stories that connect causal trend context to demonstrated interests |
| Zeitgeist | Rank current rapidly developing events/entities connected to user interests |

All four prompts see the same history, session, contexts, and current candidate list. They differ in system prompt,
`[INTENT]`, and `[INTENT OBJECTIVE]`. Candidate display numbers are reading aids and cannot be emitted.

## Reward

For a single intent query `q_s`, rank only the candidates in the current impression:

```text
R_source = 0.7 * NDCG@10(q_s, current intent targets)
         + 0.3 * mean sigmoid(
               (cos(q_s, positive) - cos(q_s, top-5 hard negative)) / 0.05
           )

R_total = 0.99 * R_source + 0.01 * R_format
```

Invalid JSON receives zero total reward. Queries above 220 tokens are truncated for retrieval and receive reduced
format credit. There is no joint union reward or cross-intent collapse penalty during training because the four
intents are separate sequences. Union ranking remains an offline inference metric after four calls are combined.

## Data Balance

| Split / intent | Personalized | Exploratory | Trending | Zeitgeist |
|---|---:|---:|---:|---:|
| Full train rows | 82,660 | 52,971 | 84,500 | 21,934 |
| Full validation rows | 4,835 | 3,042 | 4,924 | 1,312 |
| Full test rows | 9,558 | 6,235 | 9,821 | 2,634 |
| 400-step train manifest | 3,200 | 3,200 | 3,200 | 3,200 |
| Fixed validation | 32 | 32 | 32 | 32 |

The deterministic train manifest contains 12,800 unique rows. Every batch has 32 prompts: exactly eight from each
intent. Sampling is without replacement. Final reporting should include macro per-intent metrics and micro metrics
on the natural held-out test distribution.

## Training Configuration

| Item | Value |
|---|---|
| Policy | `Qwen/Qwen3-4B-Instruct-2507`, no-think, no SFT warmup |
| Steps | 400 |
| Batch | 32 prompts: 8 per intent |
| GRPO group | `n=4` for the same `(impression, intent)` |
| Rollout sampling | temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.0 |
| Validation | fixed 128 rows, greedy `n=1`, 32 per intent |
| Learning rate / KL | `5e-7` / `0.01` |
| Prompt / response limit | 9,216 / 384 tokens |
| Save / validation frequency | 25 / 10 steps |

The selected training set has no malformed 32-row batches. The longest checked selected prompt is 8,549 tokens,
below the 9,216-token limit. Prompt/parser/reward tests pass, and the live embedding reward smoke returned non-zero
NDCG, semantic reward, and Recall@5.

## Artifacts

- Prompt: `src/mind_candidate_aware_intent_prompt.py`
- Data builder: `src/prepare_mind_candidate_aware_grpo_data.py`
- Reward: `src/compute_mind_candidate_aware_intent_reward.py`
- Balanced manifest builder: `src/build_mind_balanced_grpo_manifest.py`
- Launcher: `scripts/run_mind_candidate_aware_intent_grpo.sh`
- Full data: `data/processed/mind_candidate_aware_intent_next1`
- Balanced run data: `data/processed/mind_candidate_aware_intent_next1_balanced_400`
- Experiment: `mind_candidate_aware_intent_next1_v1_400step`

## Run Status

Started from base on 2026-07-16 (Pacific time) in tmux session `mind_candidate_intent_next1_0717`.

Base validation uses 32 rows per intent:

| Intent | NDCG@10 | Recall@5 | Recall@10 | Parse success |
|---|---:|---:|---:|---:|
| Personalized | 0.3213 | 0.3594 | 0.5625 | 1.0000 |
| Exploratory | 0.1477 | 0.1875 | 0.2656 | 1.0000 |
| Trending | 0.4511 | 0.6094 | 0.7188 | 1.0000 |
| Zeitgeist | 0.4428 | 0.5469 | 0.7188 | 1.0000 |
| Macro | 0.3407 | 0.4258 | 0.5664 | 1.0000 |

Step 1 contains 32 unique `(impression, intent)` groups and exactly four rollouts per group. Each intent contributes
eight groups. Train reward mean/range is `0.3369 / [0.0104, 1.0000]`; actor PG loss is `-0.00475`, KL loss is
`0.00142`, and aborted response rate is zero. All 128 rollout outputs parse successfully; mean query length is 88.0
tokens and no query exceeds the 220-token hard cap.

- Structured metrics: `logs/grpo_mind_candidate_aware/file/mind_candidate_aware_intent_next1_v1_400step.jsonl`
- Rollouts: `logs/grpo_mind_candidate_aware/rollouts/mind_candidate_aware_intent_next1_v1_400step`
- Checkpoints: `checkpoints/mind_candidate_aware_intent_next1_v1_400step`
