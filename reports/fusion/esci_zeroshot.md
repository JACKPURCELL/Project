# ESCI retrieval fusion — ESCI zero-shot (base)

- Checkpoint: `Qwen/Qwen3-4B-Instruct-2507` (zero-shot unless stated)
- 400 test queries x 3 intents, full 205,594-product catalog, NDCG@10
- Generation prompts unchanged; fusion happens after generation, at scoring time.

### NDCG@10 by fusion variant

`alpha=1.0` is the generated description alone; `alpha=0.0` is the raw search query alone. Both endpoints are controls and should reproduce the published rows.

| intent | alpha=0.0 | alpha=0.1 | alpha=0.2 | alpha=0.3 | alpha=0.4 | alpha=0.5 | alpha=0.6 | alpha=0.7 | alpha=0.8 | alpha=0.9 | alpha=1.0 | rrf | max | best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.5265 | 0.5307 | 0.5336 | 0.5262 | 0.5245 | 0.5133 | 0.4964 | 0.4777 | 0.4556 | 0.4336 | 0.3971 | 0.4778 | 0.4752 | **alpha=0.2 0.5336** |
| substitute | 0.1463 | 0.1476 | 0.1491 | 0.1478 | 0.1498 | 0.1500 | 0.1467 | 0.1406 | 0.1390 | 0.1364 | 0.1296 | 0.1452 | 0.1343 | **alpha=0.5 0.1500** |
| complement | 0.0864 | 0.0916 | 0.0949 | 0.0977 | 0.1043 | 0.1105 | 0.1076 | 0.1075 | 0.1021 | 0.0962 | 0.0895 | 0.1061 | 0.0847 | **alpha=0.5 0.1105** |
| **MACRO** | 0.2531 | 0.2566 | 0.2592 | 0.2572 | 0.2596 | 0.2579 | 0.2502 | 0.2419 | 0.2322 | 0.2221 | 0.2054 | 0.2430 | 0.2314 | **alpha=0.4 0.2596** |

### Held-out variant selection

The `best` column above is chosen on the same rows it is measured on, which overstates
the gain. Here the variant is chosen on one half and scored on the other (2-fold, then
averaged). `gen only` and `aux only` need no tuning, so they are unaffected and act as
the reference points.

| intent | gen only (a=1) | aux only (a=0) | held-out fusion | vs gen | picked |
|---|---|---|---|---|---|
| exact | 0.3971 | 0.5265 | **0.5336** | +0.1365 | alpha=0.2/alpha=0.2 |
| substitute | 0.1296 | 0.1463 | **0.1471** | +0.0175 | alpha=0.5/alpha=0.1 |
| complement | 0.0895 | 0.0864 | **0.1041** | +0.0146 | alpha=0.5/alpha=0.7 |
| **MACRO** | 0.2054 | 0.2531 | **0.2616** | +0.0562 | |

