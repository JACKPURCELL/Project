# MIND User-Description B2: Qwen Base Fixed-256

## Change

B2 describes the reader in natural language and removes the fixed basketball example and percentage template.
For Exploratory, it asks for a positive adjacent or emerging interest that is meaningfully different from the
reader's dominant history, grounded in weak signals, the current session, or a clear semantic bridge.

## Same-Backend Result

Both conditions use `Qwen/Qwen3-4B-Instruct-2507`, Transformers greedy decoding, and the same fixed 256 rows.

| Intent | A NDCG@10 | B2 NDCG@10 | Delta | A Recall@5 | B2 Recall@5 | A Recall@10 | B2 Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Overall | 0.3048 | **0.3620** | **+0.0571** | 0.3503 | **0.4416** | 0.5429 | **0.6089** |
| Personalized | 0.3329 | **0.4428** | +0.1100 | 0.3863 | **0.5191** | 0.5464 | **0.6806** |
| Exploratory | 0.2152 | **0.2640** | +0.0488 | 0.2357 | **0.3685** | 0.4401 | **0.5221** |
| Trending | 0.3215 | **0.3469** | +0.0254 | 0.3950 | **0.4412** | 0.5353 | **0.6339** |
| Zeitgeist | 0.3498 | **0.3942** | +0.0443 | 0.3841 | **0.4375** | **0.6497** | 0.5990 |

Paired bootstrap, 20,000 resamples:

| Scope / Metric | Delta | 95% CI |
|---|---:|---:|
| Overall NDCG@10 | +0.0571 | [+0.0247, +0.0893] |
| Overall Recall@5 | +0.0913 | [+0.0433, +0.1398] |
| Exploratory NDCG@10 | +0.0488 | [-0.0051, +0.1054] |
| Exploratory Recall@5 | +0.1328 | [+0.0234, +0.2422] |
| Exploratory semantic reward | +0.0545 | [+0.0095, +0.1025] |

## Output Quality

| Metric | A | B2 |
|---|---:|---:|
| Parse success | 1.000 | 1.000 |
| Too-short rate | 0.176 | 0.000 |
| Average query length | 116.8 | 147.6 |
| Reader-centered wording | 0 / 256 | 256 / 256 |
| Percentage-template wording | 12 / 256 | 0 / 256 |
| NBA/basketball example terms | 229 / 256 | 10 / 256 |

## Decision

Use B2 for the next GRPO run. Keep per-intent validation metrics, especially Exploratory NDCG@10 and Recall@5,
because its 64-row NDCG confidence interval is still wide. Do not use the earlier user-description B1 prompt.
