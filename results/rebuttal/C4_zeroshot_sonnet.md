# Amazon-C4 zero-shot (sonnet, 1,024 rows, 1,058,417-item catalogue)

Frozen retriever Qwen3-Embedding-4B, greedy decode, no training anywhere.


## Arms

| arm | NDCG@10 | NDCG@100 | R@10 | R@100 | R@1000 | MRR | parse |
|---|---|---|---|---|---|---|---|
| raw query (floor) | 0.1133 | 0.1615 | 0.1924 | 0.4326 | 0.6963 | 0.0992 | 1.000 |
| single query | 0.1171 | 0.1728 | 0.2012 | 0.4795 | 0.7422 | 0.1024 | 0.999 |
| lane: object | 0.1157 | 0.1710 | 0.2061 | 0.4844 | 0.7363 | 0.0994 | 0.999 |
| lane: function | 0.1178 | 0.1714 | 0.1992 | 0.4648 | 0.7334 | 0.1038 | 0.999 |
| lane: constraint | 0.1112 | 0.1678 | 0.1904 | 0.4697 | 0.7197 | 0.0982 | 0.998 |
| lane: persona | 0.1141 | 0.1707 | 0.1934 | 0.4756 | 0.7266 | 0.1008 | 0.999 |
| lane: v1_literal | 0.1214 | 0.1718 | 0.2148 | 0.4697 | 0.7305 | 0.1025 | 0.998 |
| lane: v1_category | 0.1123 | 0.1703 | 0.1953 | 0.4814 | 0.7344 | 0.0987 | 0.998 |
| lane: v1_constraint | 0.1100 | 0.1629 | 0.1934 | 0.4541 | 0.7178 | 0.0954 | 0.997 |
| **SET v1 = literal+category+constraint** | 0.1159 | 0.1732 | 0.2051 | 0.4883 | 0.7500 | 0.1003 | 0.998 |
| **SET v2 = object+function+persona** | 0.1223 | 0.1778 | 0.2041 | 0.4775 | 0.7461 | 0.1086 | 0.999 |
| **SET v3 = v2 + constraint (4 lanes)** | 0.1194 | 0.1760 | 0.2002 | 0.4766 | 0.7412 | 0.1063 | 0.999 |

## Q4 — where the target sits in 1,058,417 items (decides the metric cutoff)

| arm | p10 | p25 | median | p75 | p90 | share rank>1000 |
|---|---|---|---|---|---|---|
| raw query (floor) | 3 | 19 | 172 | 1672 | 16921 | 0.000 |
| single query | 3 | 17 | 119 | 1118 | 13361 | 0.001 |
| lane: object | 4 | 16 | 113 | 1187 | 12757 | 0.001 |
| lane: function | 3 | 16 | 140 | 1213 | 12842 | 0.001 |
| lane: constraint | 3 | 16 | 136 | 1351 | 13175 | 0.002 |
| lane: persona | 3 | 18 | 122 | 1354 | 13269 | 0.001 |
| lane: v1_literal | 3 | 17 | 132 | 1236 | 13542 | 0.002 |
| lane: v1_category | 3 | 16 | 116 | 1150 | 11297 | 0.002 |
| lane: v1_constraint | 4 | 18 | 130 | 1322 | 13456 | 0.003 |
| **SET v1 = literal+category+constraint** | 2 | 9 | 44 | 194 | 508 | 0.250 |
| **SET v2 = object+function+persona** | 2 | 8 | 46 | 194 | 497 | 0.254 |
| **SET v3 = v2 + constraint (4 lanes)** | 2 | 9 | 46 | 192 | 455 | 0.259 |

(Ranks beyond top-1000 are not resolved by this dump, so the percentiles are conditioned on a hit and the last column carries the rest.)


## Q1 — lane divergence (collapse-risk prior)

| set | pair | Jaccard@10 | Jaccard@100 | overlap@1000 |
|---|---|---|---|---|
| v3 | object ∩ function | 0.357 | 0.462 | 0.533 |
| v3 | object ∩ constraint | 0.376 | 0.485 | 0.556 |
| v3 | object ∩ persona | 0.390 | 0.498 | 0.564 |
| v3 | function ∩ constraint | 0.460 | 0.551 | 0.611 |
| v3 | function ∩ persona | 0.440 | 0.527 | 0.595 |
| v3 | constraint ∩ persona | 0.443 | 0.531 | 0.594 |
| v1 | v1_literal ∩ v1_category | 0.315 | 0.420 | 0.501 |
| v1 | v1_literal ∩ v1_constraint | 0.367 | 0.470 | 0.538 |
| v1 | v1_category ∩ v1_constraint | 0.373 | 0.475 | 0.545 |

For reference, the same statistic on the tasks already in the paper is reported in `G_gating_diversity`; a Jaccard@10 near 0 means the lanes are genuinely retrieving different regions of the catalogue and fusion has something to combine. The comparison that matters here is v1 against v3: v1 splits by **register** (the same content rewritten into title language, description language, spec language) and v3 splits by **inference** (different conclusions drawn about the product), and only one of those needs to produce lists that differ.


## Q2 — is `object` the bimodal lane?

| lane | share rank=1 | share ≤10 | share ≤100 | share >1000 (miss) | NDCG@10 among hits |
|---|---|---|---|---|---|
| object | 0.0508 | 0.2061 | 0.4844 | 0.0010 | 0.1158 |
| function | 0.0557 | 0.1992 | 0.4648 | 0.0010 | 0.1180 |
| constraint | 0.0459 | 0.1904 | 0.4697 | 0.0020 | 0.1114 |
| persona | 0.0498 | 0.1934 | 0.4756 | 0.0010 | 0.1142 |
| single | 0.0518 | 0.2012 | 0.4795 | 0.0010 | 0.1172 |

A lane is bimodal in the sense that matters here if it wins outright (rank 1) far more often than the others *and* misses far more often than the others — that is the shape that makes a rank-1-heavy reward worth more than a smooth one.


## Q3 — do the conditional lanes pay off where their cue is present?

| lane | cue | n | lane NDCG@10 | fused NDCG@10 | fused-without-this-lane | Δ |
|---|---|---|---|---|---|---|
| persona | present | 266 | 0.1490 | 0.1437 | 0.1377 | +0.0059 |
| persona | absent | 758 | 0.1019 | 0.1109 | 0.1111 | -0.0001 |
| constraint | present | 325 | 0.1240 | 0.1243 | 0.1303 | -0.0059 |
| constraint | absent | 699 | 0.1053 | 0.1171 | 0.1186 | -0.0015 |

The lane was designed on the claim that its cue is present in only part of the data (persona 26.8%, constraint ~18% negation / 12.5% compatibility / 5.1% material). If the `Δ` column is positive on *present* and ~0 on *absent*, the lane is doing the job it was specified for and a gate could skip it elsewhere; if it is flat across both, the lane is adding generic signal and the cue story is wrong.


## Generation shape

| lane | parse | mean raw words | mean query words | p95 query words | truncated |
|---|---|---|---|---|---|
| single | 0.999 | 35.0 | 31.8 | 47 | 0.000 |
| object | 0.999 | 34.2 | 30.5 | 42 | 0.000 |
| function | 0.999 | 35.1 | 32.2 | 48 | 0.000 |
| constraint | 0.998 | 34.7 | 31.7 | 48 | 0.000 |
| persona | 0.999 | 44.9 | 41.1 | 56 | 0.000 |
