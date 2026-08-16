# Amazon-C4: base vs trained, held-out queries only (2,048 rows)

Sampled from the 5,223 qids never seen in training. Frozen Qwen3-Embedding-4B over the 1,058,417-item catalogue; lanes fused with zmax, equal weight, nothing tuned.


| arm | NDCG@10 | NDCG@100 | R@10 | R@100 | R@1000 |
|---|---|---|---|---|---|
| raw query (floor) | 0.1137 | 0.1624 | 0.1841 | 0.4287 | 0.6880 |
| base 4B, single query | 0.0887 | 0.1327 | 0.1548 | 0.3760 | 0.6499 |
| base 4B, v1 fused | 0.1010 | 0.1491 | 0.1650 | 0.4077 | 0.6768 |
| **trained, v1 fused** | 0.1103 | 0.1593 | 0.1772 | 0.4224 | 0.6904 |

## Per lane

| arm :: lane | NDCG@10 | NDCG@100 | parse |
|---|---|---|---|
| base 4B, v1 fused :: v1_literal | 0.0875 | 0.1295 | 0.906 |
| base 4B, v1 fused :: v1_category | 0.0901 | 0.1373 | 0.999 |
| base 4B, v1 fused :: v1_constraint | 0.0860 | 0.1322 | 0.993 |
| **trained, v1 fused** :: v1_literal | 0.1069 | 0.1551 | 1.000 |
| **trained, v1 fused** :: v1_category | 0.1046 | 0.1519 | 1.000 |
| **trained, v1 fused** :: v1_constraint | 0.1030 | 0.1505 | 1.000 |

## Paired bootstrap (10,000 resamples over rows)

| comparison | k | Δ | 95% CI | p |
|---|---|---|---|---|
| **trained, v1 fused** vs raw query (floor) | 10 | -0.0034 | [-0.0089, +0.0023] | 0.2488 |
| **trained, v1 fused** vs raw query (floor) | 100 | -0.0031 | [-0.0079, +0.0017] | 0.2104 |
| **trained, v1 fused** vs base 4B, v1 fused | 10 | +0.0093 | [+0.0040, +0.0147] | 0.0004 |
| **trained, v1 fused** vs base 4B, v1 fused | 100 | +0.0102 | [+0.0055, +0.0149] | 0.0000 |
| **trained, v1 fused** vs base 4B, single query | 10 | +0.0216 | [+0.0140, +0.0291] | 0.0000 |
| **trained, v1 fused** vs base 4B, single query | 100 | +0.0266 | [+0.0198, +0.0332] | 0.0000 |
