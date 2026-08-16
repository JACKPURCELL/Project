# C group — direct measurement of structural dilution: amazon

- 2048 (sample, gold-intent) rows from the §0 artefacts. Offline throughout.

## C1 — query-embedding geometry

Cosine **distance** (1 - cos) between the m lane queries of the same sample. If decomposition does anything geometrically, training should push the lanes apart.

| arm | mean pairwise cosine distance [95% CI] | n |
|---|---|---|
| intentq | 0.3795 [0.3722, 0.3870] | 2048 |
| base_perintent | 0.4307 [0.4248, 0.4365] | 2048 |
| b2_t10_s0 | nan [nan, nan] | 0 |

**INTENT-Q − base per-intent: -0.0513 [-0.0585, -0.0439], p=0.0000** (795 up / 1253 down / 0 tied of 2048).

### Pairwise lane distance — intentq

| | personalized | complementary | trending | brand_loyalty |
|---|---|---|---|---|
| personalized | 0.000 | 0.390 | 0.406 | 0.236 |
| complementary | 0.390 | 0.000 | 0.475 | 0.362 |
| trending | 0.406 | 0.475 | 0.000 | 0.409 |
| brand_loyalty | 0.236 | 0.362 | 0.409 | 0.000 |

### Pairwise lane distance — base_perintent

| | personalized | complementary | trending | brand_loyalty |
|---|---|---|---|---|
| personalized | 0.000 | 0.496 | 0.405 | 0.294 |
| complementary | 0.496 | 0.000 | 0.505 | 0.486 |
| trending | 0.405 | 0.505 | 0.000 | 0.401 |
| brand_loyalty | 0.294 | 0.486 | 0.401 | 0.000 |

### Pairwise lane distance — b2_t10_s0

| | personalized | complementary | trending | brand_loyalty |
|---|---|---|---|---|
| personalized | 0.000 | nan | nan | nan |
| complementary | nan | 0.000 | nan | nan |
| trending | nan | nan | 0.000 | nan |
| brand_loyalty | nan | nan | nan | 0.000 |

### Cosine similarity of each lane to the trained single-query arm — intentq

| lane | cos to single-query | n |
|---|---|---|
| personalized | 0.5221 | 2048 |
| complementary | 0.4807 | 2048 |
| trending | 0.5784 | 2048 |
| brand_loyalty | 0.5204 | 2048 |

### Cosine similarity of each lane to the trained single-query arm — base_perintent

| lane | cos to single-query | n |
|---|---|---|
| personalized | 0.5479 | 2046 |
| complementary | 0.4854 | 2042 |
| trending | 0.5553 | 2042 |
| brand_loyalty | 0.5470 | 2048 |

### Cosine similarity of each lane to the trained single-query arm — b2_t10_s0

| lane | cos to single-query | n |
|---|---|---|

## C2 — overlap of what the lanes actually retrieve

Jaccard of the top-k id sets and RBO(p=0.9) over the ranked prefixes, averaged over lane pairs within a sample. Low overlap = the lanes are reading different regions of the catalogue rather than resampling one.

| arm | Jaccard@10 | Jaccard@100 | RBO@100 (p=0.9) | n |
|---|---|---|---|---|
| intentq | 0.2330 | 0.2787 | 0.2853 | 12288 |
| base_perintent | 0.1296 | 0.1674 | 0.1659 | 12247 |
| b2_t10_s0 | 0.2667 | 0.4007 | 0.3268 | 12288 |

## C3 — which lane does the single query actually sit on

For each sample, the lane whose query embedding is closest to the trained single-query embedding. If one direction dominates the neighbourhood, this distribution is skewed rather than uniform — the first direct test of "the dominant intent controls the neighbourhood".

### intentq

| lane | share of samples nearest to it |
|---|---|
| personalized | 21.2% |
| complementary | 18.1% |
| trending | 42.6% |
| brand_loyalty | 18.1% |

(uniform would be 25.0% each; n=2048)

### base_perintent

| lane | share of samples nearest to it |
|---|---|
| personalized | 24.7% |
| complementary | 19.2% |
| trending | 31.7% |
| brand_loyalty | 24.4% |

(uniform would be 25.0% each; n=2048)

### b2_t10_s0

| lane | share of samples nearest to it |
|---|---|
| personalized | 100.0% |
| complementary | 0.0% |
| trending | 0.0% |
| brand_loyalty | 0.0% |

(uniform would be 25.0% each; n=2048)

## C4 — where the target sits, before and after training

Global rank of the target in **the gold lane's own list** (this row is oracle-routed on purpose: it asks what training did to that lane, not what an end-to-end system delivers). Lower is better.

| gold intent | arm | median rank | p25 | p75 | share in top-10 | share in top-100 | n |
|---|---|---|---|---|---|---|---|
| personalized | base_perintent | 1944 | 233 | 12678 | 4.1% | 16.8% | 512 |
| personalized | intentq | 1403 | 191 | 9754 | 5.7% | 18.6% | 512 |
| complementary | base_perintent | 4740 | 1510 | 15614 | 1.0% | 4.3% | 512 |
| complementary | intentq | 1672 | 234 | 4497 | 6.1% | 17.4% | 512 |
| trending | base_perintent | 9122 | 1179 | 24800 | 1.6% | 8.2% | 512 |
| trending | intentq | 6258 | 678 | 22054 | 2.9% | 9.2% | 512 |
| brand_loyalty | base_perintent | 5073 | 296 | 20422 | 8.4% | 18.4% | 512 |
| brand_loyalty | intentq | 2190 | 76 | 17311 | 13.1% | 26.6% | 512 |

