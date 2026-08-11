# MIND retrieval fusion — MIND TRAINED v7 step400

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf` (zero-shot unless stated)
- 512/intent balanced sample (seed 42), impression candidate pool, NDCG@10
- Auxiliary signal: `--aux intent` (each intent uses its own context block: personalized=long-term click history+current session; exploratory=current session; trending=trending context; zeitgeist=zeitgeist context)
- Auxiliary text trimmed to 150 words (embedding server caps at 512 tokens)
- Generation prompts unchanged; fusion happens after generation, at scoring time.

### NDCG@10 by fusion variant

`alpha=1.0` is the generated description alone; `alpha=0.0` is the `--aux intent` context alone (no generation). Both endpoints are controls.

| intent | alpha=0.0 | alpha=0.1 | alpha=0.2 | alpha=0.3 | alpha=0.4 | alpha=0.5 | alpha=0.6 | alpha=0.7 | alpha=0.8 | alpha=0.9 | alpha=1.0 | rrf | max | best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.3694 | 0.3885 | 0.4008 | 0.4145 | 0.4263 | 0.4285 | 0.4251 | 0.4230 | 0.4188 | 0.4135 | 0.4094 | 0.3864 | 0.4059 | **alpha=0.5 0.4285** |
| exploratory | 0.4245 | 0.4234 | 0.4266 | 0.4326 | 0.4277 | 0.4277 | 0.4265 | 0.4280 | 0.4276 | 0.4221 | 0.4184 | 0.4117 | 0.4330 | **max 0.4330** |
| trending | 0.5222 | 0.5242 | 0.5176 | 0.5108 | 0.5067 | 0.5019 | 0.4987 | 0.4928 | 0.4916 | 0.4876 | 0.4844 | 0.4905 | 0.5224 | **alpha=0.1 0.5242** |
| zeitgeist | 0.3575 | 0.3844 | 0.4191 | 0.4363 | 0.4438 | 0.4461 | 0.4485 | 0.4473 | 0.4495 | 0.4495 | 0.4455 | 0.3726 | 0.4438 | **alpha=0.9 0.4495** |
| **MACRO** | 0.4184 | 0.4301 | 0.4410 | 0.4485 | 0.4511 | 0.4511 | 0.4497 | 0.4478 | 0.4469 | 0.4432 | 0.4394 | 0.4153 | 0.4513 | **max 0.4513** |

### Held-out variant selection

The `best` column above is chosen on the same rows it is measured on, which overstates
the gain. Here the variant is chosen on one half and scored on the other (2-fold, then
averaged). `gen only` and `aux only` need no tuning, so they are unaffected and act as
the reference points.

| intent | gen only (a=1) | aux only (a=0) | held-out fusion | vs gen | picked |
|---|---|---|---|---|---|
| personalized | 0.4094 | 0.3694 | **0.4251** | +0.0157 | alpha=0.6/alpha=0.5 |
| exploratory | 0.4184 | 0.4245 | **0.4302** | +0.0118 | alpha=0.3/max |
| trending | 0.4844 | 0.5222 | **0.5179** | +0.0335 | max/alpha=0.0 |
| zeitgeist | 0.4455 | 0.3575 | **0.4439** | -0.0015 | alpha=0.6/alpha=0.7 |
| **MACRO** | 0.4394 | 0.4184 | **0.4543** | +0.0149 | |

