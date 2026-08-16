# Cross-category generalisation — vg

Macro NDCG@10 over the four intents, oracle routing (the paper's main-table protocol). The pipeline is Beauty's, parameterised by category: same benchmark variant (`5core/timestamp`, matched by row count), same intent rules and thresholds, same document truncation, same balanced training size.


| arm | macro@10 | brand_loyalty | complementary | personalized | trending |
|---|---|---|---|---|---|
| base 4B, single query | 0.0087 | 0.0141 | 0.0069 | 0.0061 | 0.0077 |
| base 4B, per-intent | 0.0080 | 0.0118 | 0.0040 | 0.0112 | 0.0049 |
| Beauty-trained, single query | 0.0152 | 0.0266 | 0.0064 | 0.0155 | 0.0123 |
| **Beauty-trained, per-intent (transfer)** | 0.0170 | 0.0270 | 0.0158 | 0.0154 | 0.0097 |
| category-trained, single query | 0.0124 | 0.0220 | 0.0053 | 0.0131 | 0.0093 |
| **category-trained, per-intent** | 0.0179 | 0.0247 | 0.0143 | 0.0176 | 0.0151 |

## Paired bootstrap (10,000 resamples over rows shared by both arms)

| comparison | Δ macro@10 | 95% CI | p | n rows |
|---|---|---|---|---|
| decomposition, base model | -0.0004 | [-0.0033, +0.0024] | 0.8154 | 1,958 |
| decomposition, Beauty-trained | +0.0002 | [-0.0031, +0.0033] | 0.9126 | 1,958 |
| decomposition, category-trained | +0.0038 | [+0.0005, +0.0071] | 0.0236 | 1,958 |
| transfer of training (no retraining) | +0.0061 | [+0.0032, +0.0092] | 0.0000 | 1,958 |
| category training over transfer | +0.0014 | [-0.0014, +0.0042] | 0.3292 | 1,958 |
| decomposition, joint-trained | _per-row values not available_ | — | — | — |
| joint training vs training on this category | _per-row values not available_ | — | — | — |
| joint training vs Beauty-only transfer | _per-row values not available_ | — | — | — |

Note on absolute values: this category's catalogue and intent mix differ from Beauty's, so scores are not comparable *across* categories — only the within-category arm differences are.

