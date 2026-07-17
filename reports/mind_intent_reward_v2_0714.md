# MIND Intent GRPO Reward V2 Run

## Run Definition

| Item | Value |
|---|---|
| Experiment | `mind_semantic_qwen3_4b_intent_causal_reward_v2_400step` |
| Policy | `Qwen/Qwen3-4B-Instruct-2507`, no-think |
| Steps | 400 |
| Batch / rollouts | 64 prompts, `n=4` (256 generations/step) |
| Intent balance | 16 Personalized / 16 Exploratory / 16 Trending / 16 Zeitgeist per step |
| Validation | Fixed 256 rows, every 10 steps, sampled `n=1` |
| Checkpoint | Every 25 steps; includes `data.pt` StatefulDataLoader position |

The previous causal run was stopped after step 351. Its latest complete checkpoint is
`checkpoints/mind_semantic_qwen3_4b_intent_causal_400step/global_step_350`.

## Reward and Advantage

```text
valid:   R = NDCG@10 + 0.1 * rank_percentile
invalid: R = 0

rank_percentile = 1 - (target_rank - 1) / (candidate_pool_size - 1)
```

- `lambda_semantic=0`; the continuous cosine-margin tie breaker is disabled.
- `lambda_format=0`; strict parse failure gates the complete reward to zero.
- `algorithm.norm_adv_by_std_in_grpo=False`; small within-group differences are not amplified by division by a
  near-zero standard deviation.

## Reproducible Sample Order

The run uses a deterministic 25,600-row manifest sampled without replacement from the unified causal training
set. Each intent contributes exactly 6,400 rows.

```text
data/processed/mind_semantic_intent_causal_balanced_400/train-00000.parquet
data/processed/mind_semantic_intent_causal_balanced_400/sample_manifest.csv
data/processed/mind_semantic_intent_causal_balanced_400/manifest_summary.json
```

| Artifact | SHA-256 |
|---|---|
| Training parquet | `a7734c6c157fa025ebde4db4349e7f6746d193f757970864e95b56508746faf7` |
| Sample manifest | `5a8247753e61c76dffb2af472b6bc341ccb12c90eae94f3ae1dc3618476fe798` |

Every ground truth and rollout records `manifest_index`, original `dataset_index`, `source_shard`, `source_row`,
`planned_batch`, and `intent_slot`. Step 1 was verified to contain exactly manifest indices `0-63` and 16 groups
per intent.

## Startup Check

| Intent | Step 0 NDCG@10 | Rank percentile | Recall@5 | V2 total reward |
|---|---:|---:|---:|---:|
| Personalized | 0.4349 | 0.7231 | 0.5328 | 0.5072 |
| Exploratory | 0.2865 | 0.5332 | 0.3411 | 0.3399 |
| Trending | 0.4171 | 0.5201 | 0.5469 | 0.4691 |
| Zeitgeist | 0.4257 | 0.6629 | 0.5312 | 0.4920 |

Step 1 completed with train reward `0.4821`, advantage range `[-0.5528, 0.3964]`, actor PG loss `-0.000159`,
KL loss `0.001172`, and 102.2 seconds wall time.

## Runtime Paths

```text
launcher:    scripts/run_mind_semantic_grpo_intent_causal_reward_v2.sh
stdout:      logs/grpo_mind_semantic/stdout/mind_semantic_qwen3_4b_intent_causal_reward_v2_400step.out
metrics:     logs/grpo_mind_semantic/file/mind_semantic_qwen3_4b_intent_causal_reward_v2_400step.jsonl
rollouts:    logs/grpo_mind_semantic/rollouts/mind_semantic_qwen3_4b_intent_causal_reward_v2_400step/
tensorboard: logs/grpo_mind_semantic/tensorboard/mind_semantic_qwen3_4b_intent_causal_reward_v2_400step/
checkpoint:  checkpoints/mind_semantic_qwen3_4b_intent_causal_reward_v2_400step/
tmux:        mind_intent_reward_v2
```
