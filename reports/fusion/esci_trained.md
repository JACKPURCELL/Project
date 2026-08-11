# ESCI retrieval fusion — ESCI TRAINED step400

- Checkpoint: `checkpoints/esci_multi_intent_400step/global_step_400/actor/merged_hf` (zero-shot unless stated)
- 400 test queries x 3 intents, full 205,594-product catalog, NDCG@10
- Generation prompts unchanged; fusion happens after generation, at scoring time.

### NDCG@10 by fusion variant

`alpha=1.0` is the generated description alone; `alpha=0.0` is the raw search query alone. Both endpoints are controls and should reproduce the published rows.

| intent | alpha=0.0 | alpha=0.1 | alpha=0.2 | alpha=0.3 | alpha=0.4 | alpha=0.5 | alpha=0.6 | alpha=0.7 | alpha=0.8 | alpha=0.9 | alpha=1.0 | rrf | max | best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.5274 | 0.5290 | 0.5307 | 0.5320 | 0.5322 | 0.5328 | 0.5321 | 0.5309 | 0.5311 | 0.5307 | 0.5286 | 0.5165 | 0.5311 | **alpha=0.5 0.5328** |
| substitute | 0.1464 | 0.1462 | 0.1462 | 0.1466 | 0.1456 | 0.1447 | 0.1449 | 0.1449 | 0.1454 | 0.1457 | 0.1457 | 0.1444 | 0.1476 | **max 0.1476** |
| complement | 0.0863 | 0.0898 | 0.0943 | 0.1004 | 0.1058 | 0.1127 | 0.1202 | 0.1232 | 0.1246 | 0.1239 | 0.1203 | 0.1106 | 0.1128 | **alpha=0.8 0.1246** |
| **MACRO** | 0.2534 | 0.2550 | 0.2571 | 0.2596 | 0.2612 | 0.2634 | 0.2657 | 0.2663 | 0.2671 | 0.2668 | 0.2649 | 0.2571 | 0.2638 | **alpha=0.8 0.2671** |

### Held-out variant selection

The `best` column above is chosen on the same rows it is measured on, which overstates
the gain. Here the variant is chosen on one half and scored on the other (2-fold, then
averaged). `gen only` and `aux only` need no tuning, so they are unaffected and act as
the reference points.

| intent | gen only (a=1) | aux only (a=0) | held-out fusion | vs gen | picked |
|---|---|---|---|---|---|
| exact | 0.5286 | 0.5274 | **0.5320** | +0.0034 | alpha=0.5/alpha=0.6 |
| substitute | 0.1457 | 0.1464 | **0.1476** | +0.0019 | max/max |
| complement | 0.1203 | 0.0863 | **0.1192** | -0.0012 | alpha=0.6/alpha=0.8 |
| **MACRO** | 0.2649 | 0.2534 | **0.2663** | +0.0014 | |

