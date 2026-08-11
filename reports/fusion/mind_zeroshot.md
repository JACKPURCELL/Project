# MIND retrieval fusion — MIND zero-shot (base)

- Checkpoint: `Qwen/Qwen3-4B-Instruct-2507` (zero-shot unless stated)
- 512/intent balanced sample (seed 42), impression candidate pool, NDCG@10
- Auxiliary signal: `--aux intent` (each intent uses its own context block: personalized=long-term click history+current session; exploratory=current session; trending=trending context; zeitgeist=zeitgeist context)
- Auxiliary text trimmed to 150 words (embedding server caps at 512 tokens)
- Generation prompts unchanged; fusion happens after generation, at scoring time.

### NDCG@10 by fusion variant

`alpha=1.0` is the generated description alone; `alpha=0.0` is the `--aux intent` context alone (no generation). Both endpoints are controls.

| intent | alpha=0.0 | alpha=0.1 | alpha=0.2 | alpha=0.3 | alpha=0.4 | alpha=0.5 | alpha=0.6 | alpha=0.7 | alpha=0.8 | alpha=0.9 | alpha=1.0 | rrf | max | best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.3686 | 0.3896 | 0.4075 | 0.4242 | 0.4330 | 0.4407 | 0.4375 | 0.4341 | 0.4295 | 0.4231 | 0.4221 | 0.3872 | 0.4192 | **alpha=0.5 0.4407** |
| exploratory | 0.4264 | 0.4198 | 0.4142 | 0.4055 | 0.3957 | 0.3848 | 0.3794 | 0.3693 | 0.3634 | 0.3549 | 0.3490 | 0.3735 | 0.4151 | **alpha=0.0 0.4264** |
| trending | 0.5228 | 0.5217 | 0.5165 | 0.5073 | 0.4949 | 0.4881 | 0.4812 | 0.4757 | 0.4705 | 0.4621 | 0.4583 | 0.4812 | 0.5106 | **alpha=0.0 0.5228** |
| zeitgeist | 0.3564 | 0.3764 | 0.3900 | 0.3938 | 0.3916 | 0.3896 | 0.3894 | 0.3898 | 0.3903 | 0.3880 | 0.3878 | 0.3589 | 0.4015 | **max 0.4015** |
| **MACRO** | 0.4186 | 0.4269 | 0.4320 | 0.4327 | 0.4288 | 0.4258 | 0.4219 | 0.4172 | 0.4134 | 0.4070 | 0.4043 | 0.4002 | 0.4366 | **max 0.4366** |

### Held-out variant selection

The `best` column above is chosen on the same rows it is measured on, which overstates
the gain. Here the variant is chosen on one half and scored on the other (2-fold, then
averaged). `gen only` and `aux only` need no tuning, so they are unaffected and act as
the reference points.

| intent | gen only (a=1) | aux only (a=0) | held-out fusion | vs gen | picked |
|---|---|---|---|---|---|
| personalized | 0.4221 | 0.3686 | **0.4407** | +0.0186 | alpha=0.5/alpha=0.5 |
| exploratory | 0.3490 | 0.4264 | **0.4264** | +0.0775 | alpha=0.0/alpha=0.0 |
| trending | 0.4583 | 0.5228 | **0.5191** | +0.0608 | alpha=0.1/alpha=0.0 |
| zeitgeist | 0.3878 | 0.3564 | **0.4015** | +0.0136 | max/max |
| **MACRO** | 0.4043 | 0.4186 | **0.4469** | +0.0426 | |

