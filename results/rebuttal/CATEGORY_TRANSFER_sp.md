# Cross-category generalisation — sp

Macro NDCG@10 over the four intents, oracle routing (the paper's main-table protocol). The pipeline is Beauty's, parameterised by category: same benchmark variant (`5core/timestamp`, matched by row count), same intent rules and thresholds, same document truncation, same balanced training size.


| arm | macro@10 | brand_loyalty | complementary | personalized | trending |
|---|---|---|---|---|---|
| base 4B, single query | 0.0277 | 0.0422 | 0.0172 | 0.0306 | 0.0210 |
| base 4B, per-intent | 0.0261 | 0.0479 | 0.0081 | 0.0325 | 0.0160 |
| Beauty-trained, single query | 0.0394 | 0.0644 | 0.0300 | 0.0336 | 0.0297 |
| **Beauty-trained, per-intent (transfer)** | 0.0453 | 0.0639 | 0.0416 | 0.0438 | 0.0319 |
| category-trained, single query | 0.0329 | 0.0547 | 0.0250 | 0.0289 | 0.0230 |
| **category-trained, per-intent** | 0.0450 | 0.0733 | 0.0409 | 0.0358 | 0.0299 |
| joint-trained (3 categories), single query | 0.0335 | 0.0563 | 0.0281 | 0.0256 | 0.0239 |
| **joint-trained (3 categories), per-intent** | 0.0428 | 0.0667 | 0.0385 | 0.0394 | 0.0266 |

## Paired bootstrap (10,000 resamples over rows shared by both arms)

| comparison | Δ macro@10 | 95% CI | p | n rows |
|---|---|---|---|---|
| decomposition, base model | -0.0011 | [-0.0056, +0.0034] | 0.6306 | 1,998 |
| decomposition, Beauty-trained | +0.0070 | [+0.0022, +0.0118] | 0.0056 | 2,004 |
| decomposition, category-trained | +0.0104 | [+0.0060, +0.0148] | 0.0000 | 2,003 |
| transfer of training (no retraining) | +0.0147 | [+0.0097, +0.0196] | 0.0000 | 2,000 |
| category training over transfer | -0.0008 | [-0.0043, +0.0027] | 0.6834 | 2,002 |
| decomposition, joint-trained | +0.0085 | [+0.0040, +0.0130] | 0.0002 | 2,005 |
| joint training vs training on this category | -0.0018 | [-0.0056, +0.0020] | 0.3390 | 2,003 |
| joint training vs Beauty-only transfer | -0.0026 | [-0.0062, +0.0012] | 0.1726 | 2,004 |

Note on absolute values: this category's catalogue and intent mix differ from Beauty's, so scores are not comparable *across* categories — only the within-category arm differences are.

