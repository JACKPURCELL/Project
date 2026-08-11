# Amazon Beauty retrieval fusion — Amazon TRAINED step400

- Checkpoint: `checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf` (zero-shot unless stated)
- 512/intent balanced sample (seed 42), full 43,982-product catalog, NDCG@10
- Auxiliary signal: `--aux intent`
- Auxiliary text trimmed to 150 words (embedding server caps at 512 tokens)
- Generation prompts unchanged; fusion happens after generation, at scoring time.

### NDCG@10 by fusion variant

`alpha=1.0` is the generated description alone; `alpha=0.0` is the `--aux intent` context alone (no generation). Both endpoints are controls.

| intent | alpha=0.0 | alpha=0.1 | alpha=0.2 | alpha=0.3 | alpha=0.4 | alpha=0.5 | alpha=0.6 | alpha=0.7 | alpha=0.8 | alpha=0.9 | alpha=1.0 | rrf | max | best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.0223 | 0.0242 | 0.0292 | 0.0273 | 0.0333 | 0.0304 | 0.0273 | 0.0275 | 0.0299 | 0.0312 | 0.0313 | 0.0298 | 0.0294 | **alpha=0.4 0.0333** |
| complementary | 0.0110 | 0.0139 | 0.0207 | 0.0225 | 0.0260 | 0.0278 | 0.0296 | 0.0292 | 0.0298 | 0.0298 | 0.0304 | 0.0253 | 0.0296 | **alpha=1.0 0.0304** |
| trending | 0.0000 | 0.0000 | 0.0000 | 0.0050 | 0.0086 | 0.0126 | 0.0137 | 0.0147 | 0.0147 | 0.0154 | 0.0139 | 0.0090 | 0.0139 | **alpha=0.9 0.0154** |
| brand_loyalty | 0.0297 | 0.0330 | 0.0433 | 0.0539 | 0.0653 | 0.0709 | 0.0734 | 0.0750 | 0.0777 | 0.0787 | 0.0787 | 0.0592 | 0.0752 | **alpha=0.9 0.0787** |
| **MACRO** | 0.0157 | 0.0178 | 0.0233 | 0.0272 | 0.0333 | 0.0354 | 0.0360 | 0.0366 | 0.0380 | 0.0388 | 0.0385 | 0.0308 | 0.0370 | **alpha=0.9 0.0388** |

### Held-out variant selection

The `best` column above is chosen on the same rows it is measured on, which overstates
the gain. Here the variant is chosen on one half and scored on the other (2-fold, then
averaged). `gen only` and `aux only` need no tuning, so they are unaffected and act as
the reference points.

| intent | gen only (a=1) | aux only (a=0) | held-out fusion | vs gen | picked |
|---|---|---|---|---|---|
| personalized | 0.0313 | 0.0223 | **0.0286** | -0.0027 | alpha=0.4/alpha=0.2 |
| complementary | 0.0304 | 0.0110 | **0.0296** | -0.0007 | alpha=1.0/max |
| trending | 0.0139 | 0.0000 | **0.0154** | +0.0016 | alpha=0.9/alpha=0.9 |
| brand_loyalty | 0.0787 | 0.0297 | **0.0710** | -0.0077 | alpha=1.0/alpha=0.6 |
| **MACRO** | 0.0385 | 0.0157 | **0.0362** | -0.0024 | |

