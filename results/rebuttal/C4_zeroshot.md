# Amazon-C4 zero-shot (4b, 2,048 rows, 1,058,417-item catalogue)

Frozen retriever Qwen3-Embedding-4B, greedy decode, no training anywhere.


## Arms

| arm | NDCG@10 | NDCG@100 | R@10 | R@100 | R@1000 | MRR | parse |
|---|---|---|---|---|---|---|---|
| raw query (floor) | 0.1135 | 0.1623 | 0.1855 | 0.4302 | 0.6963 | 0.1014 | 1.000 |
| single query | 0.0949 | 0.1404 | 0.1587 | 0.3916 | 0.6553 | 0.0841 | 1.000 |
| lane: object | 0.0870 | 0.1334 | 0.1440 | 0.3765 | 0.6479 | 0.0789 | 0.997 |
| lane: function | 0.0931 | 0.1401 | 0.1558 | 0.3896 | 0.6602 | 0.0835 | 0.993 |
| lane: constraint | 0.0897 | 0.1371 | 0.1519 | 0.3911 | 0.6646 | 0.0802 | 0.997 |
| lane: persona | 0.0880 | 0.1340 | 0.1519 | 0.3809 | 0.6504 | 0.0778 | 0.960 |
| lane: v1_literal | 0.0915 | 0.1336 | 0.1562 | 0.3677 | 0.6089 | 0.0804 | 0.906 |
| lane: v1_category | 0.0944 | 0.1431 | 0.1553 | 0.3994 | 0.6621 | 0.0855 | 0.999 |
| lane: v1_constraint | 0.0851 | 0.1330 | 0.1450 | 0.3857 | 0.6567 | 0.0763 | 0.997 |
| **SET v1 = literal+category+constraint** | 0.1031 | 0.1518 | 0.1724 | 0.4165 | 0.6875 | 0.0916 | 0.967 |
| **SET v2 = object+function+persona** | 0.0991 | 0.1453 | 0.1743 | 0.4067 | 0.6860 | 0.0854 | 0.983 |
| **SET v3 = v2 + constraint (4 lanes)** | 0.0998 | 0.1466 | 0.1724 | 0.4067 | 0.6836 | 0.0871 | 0.987 |

## Q4 — where the target sits in 1,058,417 items (decides the metric cutoff)

| arm | p10 | p25 | median | p75 | p90 | share rank>1000 |
|---|---|---|---|---|---|---|
| raw query (floor) | 3 | 20 | 176 | 1796 | 19807 | 0.000 |
| single query | 5 | 31 | 256 | 2506 | 25536 | 0.000 |
| lane: object | 5 | 31 | 284 | 3061 | 29464 | 0.003 |
| lane: function | 4 | 29 | 252 | 2498 | 24771 | 0.007 |
| lane: constraint | 5 | 31 | 264 | 2516 | 25932 | 0.003 |
| lane: persona | 4 | 26 | 224 | 2109 | 25825 | 0.040 |
| lane: v1_literal | 4 | 25 | 208 | 2253 | 25635 | 0.094 |
| lane: v1_category | 4 | 28 | 248 | 2436 | 27486 | 0.001 |
| lane: v1_constraint | 5 | 31 | 260 | 2698 | 26676 | 0.003 |
| **SET v1 = literal+category+constraint** | 2 | 10 | 56 | 227 | 523 | 0.312 |
| **SET v2 = object+function+persona** | 2 | 10 | 57 | 236 | 520 | 0.314 |
| **SET v3 = v2 + constraint (4 lanes)** | 2 | 10 | 59 | 237 | 508 | 0.316 |

(Ranks beyond top-1000 are not resolved by this dump, so the percentiles are conditioned on a hit and the last column carries the rest.)


## Q1 — lane divergence (collapse-risk prior)

| set | pair | Jaccard@10 | Jaccard@100 | overlap@1000 |
|---|---|---|---|---|
| v3 | object ∩ function | 0.240 | 0.329 | 0.416 |
| v3 | object ∩ constraint | 0.261 | 0.348 | 0.435 |
| v3 | object ∩ persona | 0.253 | 0.341 | 0.427 |
| v3 | function ∩ constraint | 0.361 | 0.446 | 0.521 |
| v3 | function ∩ persona | 0.413 | 0.488 | 0.555 |
| v3 | constraint ∩ persona | 0.397 | 0.479 | 0.549 |
| v1 | v1_literal ∩ v1_category | 0.298 | 0.382 | 0.459 |
| v1 | v1_literal ∩ v1_constraint | 0.296 | 0.373 | 0.450 |
| v1 | v1_category ∩ v1_constraint | 0.311 | 0.396 | 0.474 |

For reference, the same statistic on the tasks already in the paper is reported in `G_gating_diversity`; a Jaccard@10 near 0 means the lanes are genuinely retrieving different regions of the catalogue and fusion has something to combine. The comparison that matters here is v1 against v3: v1 splits by **register** (the same content rewritten into title language, description language, spec language) and v3 splits by **inference** (different conclusions drawn about the product), and only one of those needs to produce lists that differ.


## Q2 — is `object` the bimodal lane?

| lane | share rank=1 | share ≤10 | share ≤100 | share >1000 (miss) | NDCG@10 among hits |
|---|---|---|---|---|---|
| object | 0.0435 | 0.1440 | 0.3765 | 0.0029 | 0.0872 |
| function | 0.0439 | 0.1558 | 0.3896 | 0.0073 | 0.0938 |
| constraint | 0.0430 | 0.1519 | 0.3911 | 0.0029 | 0.0900 |
| persona | 0.0366 | 0.1519 | 0.3809 | 0.0396 | 0.0916 |
| single | 0.0454 | 0.1587 | 0.3916 | 0.0000 | 0.0949 |

A lane is bimodal in the sense that matters here if it wins outright (rank 1) far more often than the others *and* misses far more often than the others — that is the shape that makes a rank-1-heavy reward worth more than a smooth one.


## Q3 — do the conditional lanes pay off where their cue is present?

| lane | cue | n | lane NDCG@10 | fused NDCG@10 | fused-without-this-lane | Δ |
|---|---|---|---|---|---|---|
| persona | present | 512 | 0.1038 | 0.1208 | 0.1196 | +0.0012 |
| persona | absent | 1536 | 0.0827 | 0.0928 | 0.0919 | +0.0009 |
| constraint | present | 666 | 0.0944 | 0.1020 | 0.1015 | +0.0005 |
| constraint | absent | 1382 | 0.0874 | 0.0988 | 0.0980 | +0.0008 |

The lane was designed on the claim that its cue is present in only part of the data (persona 26.8%, constraint ~18% negation / 12.5% compatibility / 5.1% material). If the `Δ` column is positive on *present* and ~0 on *absent*, the lane is doing the job it was specified for and a gate could skip it elsewhere; if it is flat across both, the lane is adding generic signal and the cue story is wrong.


## Generation shape

| lane | parse | mean raw words | mean query words | p95 query words | truncated |
|---|---|---|---|---|---|
| single | 1.000 | 40.8 | 38.8 | 53 | 0.000 |
| object | 0.997 | 34.9 | 31.7 | 45 | 0.003 |
| function | 0.993 | 28.4 | 26.3 | 38 | 0.000 |
| constraint | 0.997 | 36.1 | 33.4 | 49 | 0.000 |
| persona | 0.960 | 30.6 | 28.3 | 41 | 0.000 |
