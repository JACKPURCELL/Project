# Cross-category generalisation — yl

Macro NDCG@10 over the four intents, oracle routing (the paper's main-table protocol). The pipeline is Beauty's, parameterised by category: same benchmark variant (`5core/timestamp`, matched by row count), same intent rules and thresholds, same document truncation, same balanced training size.


| arm | macro@10 | complementary | locality | personalized | trending |
|---|---|---|---|---|---|
| base 4B, single query | 0.0099 | 0.0094 | 0.0090 | 0.0135 | 0.0076 |
| base 4B, per-intent | 0.0105 | 0.0060 | 0.0038 | 0.0215 | 0.0108 |
| Beauty-trained, single query | 0.0211 | 0.0339 | 0.0208 | 0.0211 | 0.0087 |
| **Beauty-trained, per-intent (transfer)** | 0.0311 | 0.0650 | 0.0092 | 0.0328 | 0.0175 |
| category-trained, single query | 0.0300 | 0.0526 | 0.0256 | 0.0296 | 0.0120 |
| **category-trained, per-intent** | 0.0448 | 0.1150 | 0.0144 | 0.0400 | 0.0100 |

## Paired bootstrap (10,000 resamples over rows shared by both arms)

| comparison | Δ macro@10 | 95% CI | p | n rows |
|---|---|---|---|---|
| decomposition, base model | +0.0011 | [-0.0022, +0.0042] | 0.5162 | 2,044 |
| decomposition, Beauty-trained | +0.0086 | [+0.0037, +0.0136] | 0.0006 | 2,045 |
| decomposition, category-trained | +0.0106 | [+0.0053, +0.0159] | 0.0000 | 2,045 |
| transfer of training (no retraining) | +0.0173 | [+0.0123, +0.0226] | 0.0000 | 2,045 |
| category training over transfer | +0.0100 | [+0.0057, +0.0147] | 0.0000 | 2,045 |
| decomposition, joint-trained | _per-row values not available_ | — | — | — |
| joint training vs training on this category | _per-row values not available_ | — | — | — |
| joint training vs Beauty-only transfer | _per-row values not available_ | — | — | — |

Note on absolute values: this category's catalogue and intent mix differ from Beauty's, so scores are not comparable *across* categories — only the within-category arm differences are.

