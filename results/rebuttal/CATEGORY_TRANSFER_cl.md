# Cross-category generalisation — cl

Macro NDCG@10 over the four intents, oracle routing (the paper's main-table protocol). The pipeline is Beauty's, parameterised by category: same benchmark variant (`5core/timestamp`, matched by row count), same intent rules and thresholds, same document truncation, same balanced training size.


| arm | macro@10 | brand_loyalty | complementary | personalized | trending |
|---|---|---|---|---|---|
| base 4B, single query | 0.0264 | 0.0501 | 0.0229 | 0.0224 | 0.0103 |
| base 4B, per-intent | 0.0248 | 0.0420 | 0.0201 | 0.0266 | 0.0103 |
| Beauty-trained, single query | 0.0357 | 0.0609 | 0.0407 | 0.0219 | 0.0191 |
| **Beauty-trained, per-intent (transfer)** | 0.0480 | 0.0725 | 0.0676 | 0.0358 | 0.0162 |
| category-trained, single query | 0.0364 | 0.0634 | 0.0388 | 0.0235 | 0.0198 |
| **category-trained, per-intent** | 0.0429 | 0.0734 | 0.0468 | 0.0315 | 0.0197 |
| joint-trained (3 categories), single query | 0.0304 | 0.0525 | 0.0285 | 0.0253 | 0.0153 |
| **joint-trained (3 categories), per-intent** | 0.0499 | 0.0821 | 0.0637 | 0.0375 | 0.0161 |

## Paired bootstrap (10,000 resamples over rows shared by both arms)

| comparison | Δ macro@10 | 95% CI | p | n rows |
|---|---|---|---|---|
| decomposition, base model | -0.0001 | [-0.0044, +0.0040] | 0.9676 | 2,040 |
| decomposition, Beauty-trained | +0.0094 | [+0.0046, +0.0144] | 0.0000 | 2,042 |
| decomposition, category-trained | +0.0050 | [+0.0005, +0.0096] | 0.0324 | 2,042 |
| transfer of training (no retraining) | +0.0156 | [+0.0107, +0.0206] | 0.0000 | 2,041 |
| category training over transfer | -0.0033 | [-0.0083, +0.0014] | 0.1776 | 2,042 |
| decomposition, joint-trained | +0.0141 | [+0.0100, +0.0185] | 0.0000 | 2,042 |
| joint training vs training on this category | +0.0038 | [-0.0001, +0.0076] | 0.0598 | 2,042 |
| joint training vs Beauty-only transfer | +0.0004 | [-0.0042, +0.0050] | 0.8468 | 2,042 |

Note on absolute values: this category's catalogue and intent mix differ from Beauty's, so scores are not comparable *across* categories — only the within-category arm differences are.

