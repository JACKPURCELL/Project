# Cross-category generalisation — st

Macro NDCG@10 over the four intents, oracle routing (the paper's main-table protocol). The pipeline is Beauty's, parameterised by category: same benchmark variant (`5core/timestamp`, matched by row count), same intent rules and thresholds, same document truncation, same balanced training size.


| arm | macro@10 | brand_loyalty | complementary | personalized | trending |
|---|---|---|---|---|---|
| base 4B, single query | 0.1333 | 0.1757 | 0.1385 | 0.1129 | 0.1062 |
| base 4B, per-intent | 0.1909 | 0.2087 | 0.2637 | 0.1514 | 0.1397 |
| Beauty-trained, single query | 0.2912 | 0.3799 | 0.3243 | 0.2274 | 0.2334 |
| **Beauty-trained, per-intent (transfer)** | 0.3128 | 0.3211 | 0.5095 | 0.1990 | 0.2218 |
| category-trained, single query | 0.5048 | 0.6773 | 0.5682 | 0.4184 | 0.3553 |
| **category-trained, per-intent** | 0.5244 | 0.7178 | 0.6259 | 0.4112 | 0.3427 |

## Paired bootstrap (10,000 resamples over rows shared by both arms)

| comparison | Δ macro@10 | 95% CI | p | n rows |
|---|---|---|---|---|
| decomposition, base model | +0.0401 | [+0.0290, +0.0513] | 0.0000 | 2,047 |
| decomposition, Beauty-trained | +0.0094 | [-0.0021, +0.0211] | 0.1096 | 2,047 |
| decomposition, category-trained | +0.0119 | [+0.0052, +0.0188] | 0.0008 | 2,047 |
| transfer of training (no retraining) | +0.0855 | [+0.0755, +0.0958] | 0.0000 | 2,047 |
| category training over transfer | +0.1753 | [+0.1620, +0.1890] | 0.0000 | 2,047 |
| decomposition, joint-trained | _per-row values not available_ | — | — | — |
| joint training vs training on this category | _per-row values not available_ | — | — | — |
| joint training vs Beauty-only transfer | _per-row values not available_ | — | — | — |

Note on absolute values: this category's catalogue and intent mix differ from Beauty's, so scores are not comparable *across* categories — only the within-category arm differences are.

