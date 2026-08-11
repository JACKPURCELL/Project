# Amazon Beauty retrieval fusion — Amazon zero-shot (base)

- Checkpoint: `Qwen/Qwen3-4B-Instruct-2507` (zero-shot unless stated)
- 512/intent balanced sample (seed 42), full 43,982-product catalog, NDCG@10
- Auxiliary signal: `--aux intent`
- Auxiliary text trimmed to 150 words (embedding server caps at 512 tokens)
- Generation prompts unchanged; fusion happens after generation, at scoring time.

### NDCG@10 by fusion variant

`alpha=1.0` is the generated description alone; `alpha=0.0` is the `--aux intent` context alone (no generation). Both endpoints are controls.

| intent | alpha=0.0 | alpha=0.1 | alpha=0.2 | alpha=0.3 | alpha=0.4 | alpha=0.5 | alpha=0.6 | alpha=0.7 | alpha=0.8 | alpha=0.9 | alpha=1.0 | rrf | max | best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.0223 | 0.0254 | 0.0269 | 0.0254 | 0.0239 | 0.0231 | 0.0233 | 0.0243 | 0.0253 | 0.0255 | 0.0260 | 0.0254 | 0.0273 | **max 0.0273** |
| complementary | 0.0104 | 0.0121 | 0.0138 | 0.0129 | 0.0113 | 0.0077 | 0.0062 | 0.0058 | 0.0060 | 0.0054 | 0.0055 | 0.0121 | 0.0083 | **alpha=0.2 0.0138** |
| trending | 0.0000 | 0.0000 | 0.0000 | 0.0048 | 0.0074 | 0.0077 | 0.0083 | 0.0084 | 0.0086 | 0.0085 | 0.0090 | 0.0046 | 0.0090 | **alpha=1.0 0.0090** |
| brand_loyalty | 0.0316 | 0.0298 | 0.0358 | 0.0404 | 0.0473 | 0.0501 | 0.0513 | 0.0519 | 0.0533 | 0.0509 | 0.0484 | 0.0468 | 0.0455 | **alpha=0.8 0.0533** |
| **MACRO** | 0.0161 | 0.0168 | 0.0191 | 0.0209 | 0.0225 | 0.0222 | 0.0223 | 0.0226 | 0.0233 | 0.0226 | 0.0222 | 0.0222 | 0.0225 | **alpha=0.8 0.0233** |

### Held-out variant selection

The `best` column above is chosen on the same rows it is measured on, which overstates
the gain. Here the variant is chosen on one half and scored on the other (2-fold, then
averaged). `gen only` and `aux only` need no tuning, so they are unaffected and act as
the reference points.

| intent | gen only (a=1) | aux only (a=0) | held-out fusion | vs gen | picked |
|---|---|---|---|---|---|
| personalized | 0.0260 | 0.0223 | **0.0238** | -0.0022 | max/rrf |
| complementary | 0.0055 | 0.0104 | **0.0120** | +0.0066 | rrf/alpha=0.2 |
| trending | 0.0090 | 0.0000 | **0.0064** | -0.0026 | alpha=0.5/alpha=0.8 |
| brand_loyalty | 0.0484 | 0.0316 | **0.0507** | +0.0023 | alpha=0.8/alpha=0.6 |
| **MACRO** | 0.0222 | 0.0161 | **0.0232** | +0.0010 | |

