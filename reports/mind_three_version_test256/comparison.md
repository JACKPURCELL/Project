# MIND Three-Version Checkpoint Comparison

## Version Differences

| Item | Original semantic V3 | Intent-causal V1 | Balanced-reward V2 |
|---|---|---|---|
| Policy | Qwen3-4B-Instruct, shared across four intents | Same | Same |
| Query | Natural-language internal retrieval description | Same, with intent-specific objective | Same as V1 |
| Prompt/context | Each intent uses the original shared semantic prompt and available context blocks | Separate prompt per intent; Personalized/Exploratory receive history/session, Trending receives current trending context, Zeitgeist receives hourly-causal burst context | Same as V1 |
| Target horizon | Intent-matched clicks at positions 0-4 | Personalized/Exploratory: positions 0-4; Trending/Zeitgeist: position 0 | Same as V1 |
| Training rows | Natural source distribution, 354,068 rows | Natural causal source distribution, 278,504 rows | Fixed 25,600-row manifest, 6,400 rows per intent |
| Batch composition | Natural distribution, shuffled | Natural distribution, shuffled | Exactly 16 rows per intent in every 64-row batch; no replacement |
| Reward | `NDCG@10 + 0.1 * semantic_reward + 0.02 * format_reward` | Same | `NDCG@10 + 0.1 * rank_percentile`; invalid parse gets zero |
| GRPO advantage | Group-standard-deviation normalization enabled | Enabled | Disabled |
| Checkpoint selected before test | Step 375 (best = last) | Step 350 (best = last) | Step 125 (nearest saved checkpoint to online best at step 120); last = step 375 |

## Evaluation Protocol

| Item | Value |
|---|---|
| Split | MIND test |
| Rows | 256: 64 per intent |
| Shared identity | Same `anchor_impression_id`, `user_id`, and intent |
| Scoring | Current intent-causal target and impression candidate pool for every version |
| Prompt handling | Each policy uses the prompt corresponding to its training version |
| Retriever | Frozen Qwen3-Embedding-4B cosine ranker |
| Greedy | `temperature=0`, `n=1`, repetition penalty 1.05 |
| Sampling | `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0`, `n=1`, repetition penalty 1.05 |
| Sampling seed | 20260714 |

The checkpoint labels were selected from validation before this test. Test metrics were not used to rename or select a checkpoint.

## Overall Results

### Greedy

| Version / checkpoint | Role | NDCG@10 | Recall@5 | Recall@10 | Parse | Avg. query tokens |
|---|---|---:|---:|---:|---:|---:|
| Original V3 step 375 | Best / last | 0.3776 | 0.4572 | 0.6258 | 1.0000 | 126.1 |
| Intent-causal V1 step 350 | Best / last | 0.3757 | 0.4520 | 0.6193 | 1.0000 | 150.5 |
| Balanced-reward V2 step 125 | Validation-selected best | 0.3836 | 0.4659 | 0.6370 | 0.9922 | 138.9 |
| **Balanced-reward V2 step 375** | Last | **0.3947** | **0.4844** | 0.6470 | **1.0000** | 138.8 |
| Claude Sonnet 4.6 | External reference | 0.3904 | 0.4774 | **0.6719** | **1.0000** | 145.4 |

### Recommended Sampling

| Version / checkpoint | Role | NDCG@10 | Recall@5 | Recall@10 | Parse | Avg. query tokens |
|---|---|---:|---:|---:|---:|---:|
| Original V3 step 375 | Best / last | 0.3652 | 0.4328 | 0.6307 | 1.0000 | 126.5 |
| Intent-causal V1 step 350 | Best / last | 0.3726 | 0.4540 | 0.6141 | 1.0000 | 150.1 |
| Balanced-reward V2 step 125 | Validation-selected best | 0.3878 | 0.4607 | **0.6377** | 1.0000 | 140.5 |
| **Balanced-reward V2 step 375** | Last | **0.3898** | **0.4699** | 0.6361 | **1.0000** | 139.1 |

## Per-Intent NDCG@10 / Recall@5

### Greedy

| Version / checkpoint | Personalized | Exploratory | Trending | Zeitgeist |
|---|---:|---:|---:|---:|
| Original V3 step 375 | 0.3240 / **0.3888** | 0.2621 / 0.3151 | 0.4474 / 0.5469 | 0.4771 / 0.5781 |
| Intent-causal V1 step 350 | 0.3209 / 0.3289 | 0.2423 / 0.3073 | 0.4507 / 0.5469 | 0.4890 / **0.6250** |
| Balanced-reward V2 step 125 | 0.3150 / 0.3505 | 0.2720 / 0.3568 | 0.4860 / 0.6094 | 0.4616 / 0.5469 |
| Balanced-reward V2 step 375 | 0.2943 / 0.3544 | **0.3073 / 0.3958** | 0.4867 / 0.6250 | **0.4906** / 0.5625 |
| Claude Sonnet 4.6 | **0.3306** / 0.3641 | 0.2606 / 0.2799 | **0.4942 / 0.6562** | 0.4760 / 0.6094 |

### Recommended Sampling

| Version / checkpoint | Personalized | Exploratory | Trending | Zeitgeist |
|---|---:|---:|---:|---:|
| Original V3 step 375 | 0.3209 / 0.3120 | 0.2655 / 0.3411 | 0.4288 / 0.5781 | 0.4455 / 0.5000 |
| Intent-causal V1 step 350 | **0.3229 / 0.3523** | 0.2545 / 0.3229 | 0.4497 / 0.5781 | 0.4633 / 0.5625 |
| Balanced-reward V2 step 125 | 0.3228 / 0.3297 | 0.2874 / **0.3568** | 0.4638 / 0.5938 | 0.4771 / 0.5625 |
| Balanced-reward V2 step 375 | 0.2893 / 0.3276 | **0.2881** / 0.3333 | **0.4862 / 0.6250** | **0.4955 / 0.5938** |

## V2 Best-to-Last Change

| Decoding | Metric | Step 125 | Step 375 | Delta |
|---|---|---:|---:|---:|
| Greedy | NDCG@10 | 0.3836 | 0.3947 | +0.0111 |
| Greedy | Recall@5 | 0.4659 | 0.4844 | +0.0186 |
| Greedy | Recall@10 | 0.6370 | 0.6470 | +0.0099 |
| Sampling | NDCG@10 | 0.3878 | 0.3898 | +0.0020 |
| Sampling | Recall@5 | 0.4607 | 0.4699 | +0.0092 |
| Sampling | Recall@10 | 0.6377 | 0.6361 | -0.0016 |

## Takeaway

V2 step 375 is the strongest trained checkpoint on this fixed test set under both decoding modes. Under greedy decoding, it also exceeds Sonnet by 0.0043 NDCG@10 and 0.0070 Recall@5, while Sonnet leads Recall@10 by 0.0249. V2's gain is concentrated in Exploratory, Trending, and Zeitgeist; Personalized NDCG declines relative to the earlier versions and remains the main regression. Sonnet improves Personalized NDCG to 0.3306 but is weak on Exploratory, indicating that P/E performance is not explained only by policy model capacity. Greedy is the stronger single-output evaluation for V2 step 375: it exceeds sampled decoding by 0.0049 NDCG@10 and 0.0145 Recall@5. A single seeded sampling run is inherently noisier, so greedy should remain the primary deterministic comparison.

Artifacts: `data/processed/mind_semantic_common_test_256/` and `reports/mind_three_version_test256/<checkpoint>/<decoding>/`.
