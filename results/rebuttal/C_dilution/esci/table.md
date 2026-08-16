# C group — direct measurement of structural dilution: esci

- 1200 (sample, gold-intent) rows from the §0 artefacts. Offline throughout.

## C1 — query-embedding geometry

Cosine **distance** (1 - cos) between the m lane queries of the same sample. If decomposition does anything geometrically, training should push the lanes apart.

| arm | mean pairwise cosine distance [95% CI] | n |
|---|---|---|
| intentq | 0.0998 [0.0947, 0.1049] | 1200 |
| base_perintent | 0.3534 [0.3469, 0.3598] | 1197 |
| b2_t10_s0 | nan [nan, nan] | 0 |

**INTENT-Q − base per-intent: -0.2534 [-0.2609, -0.2458], p=0.0000** (6 up / 1191 down / 0 tied of 1197).

### Pairwise lane distance — intentq

| | exact | substitute | complement |
|---|---|---|---|
| exact | 0.000 | 0.018 | 0.145 |
| substitute | 0.018 | 0.000 | 0.143 |
| complement | 0.145 | 0.143 | 0.000 |

### Pairwise lane distance — base_perintent

| | exact | substitute | complement |
|---|---|---|---|
| exact | 0.000 | 0.308 | 0.352 |
| substitute | 0.308 | 0.000 | 0.393 |
| complement | 0.352 | 0.393 | 0.000 |

### Pairwise lane distance — b2_t10_s0

| | exact | substitute | complement |
|---|---|---|---|
| exact | 0.000 | nan | nan |
| substitute | nan | 0.000 | nan |
| complement | nan | nan | 0.000 |

### Cosine similarity of each lane to the trained single-query arm — intentq

| lane | cos to single-query | n |
|---|---|---|
| exact | 0.8016 | 1197 |
| substitute | 0.7983 | 1200 |
| complement | 0.7609 | 1161 |

### Cosine similarity of each lane to the trained single-query arm — base_perintent

| lane | cos to single-query | n |
|---|---|---|
| exact | 0.7789 | 1164 |
| substitute | 0.6666 | 1194 |
| complement | 0.6560 | 1197 |

### Cosine similarity of each lane to the trained single-query arm — b2_t10_s0

| lane | cos to single-query | n |
|---|---|---|

## C2 — overlap of what the lanes actually retrieve

Jaccard of the top-k id sets and RBO(p=0.9) over the ranked prefixes, averaged over lane pairs within a sample. Low overlap = the lanes are reading different regions of the catalogue rather than resampling one.

| arm | Jaccard@10 | Jaccard@100 | RBO@100 (p=0.9) | n |
|---|---|---|---|---|
| intentq | 0.6979 | 0.7097 | 0.7430 | 3516 |
| base_perintent | 0.2132 | 0.2841 | 0.2569 | 3513 |
| b2_t10_s0 | 0.5565 | 0.6025 | 0.6392 | 3600 |

## C3 — which lane does the single query actually sit on

For each sample, the lane whose query embedding is closest to the trained single-query embedding. If one direction dominates the neighbourhood, this distribution is skewed rather than uniform — the first direct test of "the dominant intent controls the neighbourhood".

### intentq

| lane | share of samples nearest to it |
|---|---|
| exact | 77.5% |
| substitute | 11.0% |
| complement | 11.5% |

(uniform would be 33.3% each; n=1200)

### base_perintent

| lane | share of samples nearest to it |
|---|---|
| exact | 82.5% |
| substitute | 8.5% |
| complement | 9.0% |

(uniform would be 33.3% each; n=1200)

### b2_t10_s0

| lane | share of samples nearest to it |
|---|---|
| exact | 100.0% |
| substitute | 0.0% |
| complement | 0.0% |

(uniform would be 33.3% each; n=1200)

## C4 — where the target sits, before and after training

Global rank of the target in **the gold lane's own list** (this row is oracle-routed on purpose: it asks what training did to that lane, not what an end-to-end system delivers). Lower is better.

| gold intent | arm | median rank | p25 | p75 | share in top-10 | share in top-100 | n |
|---|---|---|---|---|---|---|---|
| exact | base_perintent | 2 | 1 | 14 | 73.0% | 86.2% | 400 |
| exact | intentq | 1 | 1 | 4 | 85.5% | 97.0% | 400 |
| substitute | base_perintent | 20 | 4 | 160 | 42.0% | 70.0% | 400 |
| substitute | intentq | 11 | 4 | 51 | 48.5% | 82.8% | 400 |
| complement | base_perintent | 98 | 15 | 958 | 21.5% | 50.7% | 400 |
| complement | intentq | 42 | 8 | 219 | 29.0% | 64.0% | 400 |

