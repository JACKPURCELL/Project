# C group — direct measurement of structural dilution: mind

- 2048 (sample, gold-intent) rows from the §0 artefacts. Offline throughout.

## C1 — query-embedding geometry

Cosine **distance** (1 - cos) between the m lane queries of the same sample. If decomposition does anything geometrically, training should push the lanes apart.

| arm | mean pairwise cosine distance [95% CI] | n |
|---|---|---|
| intentq | 0.5837 [0.5787, 0.5887] | 2048 |
| base_perintent | 0.5738 [0.5668, 0.5807] | 2048 |
| b2_t10_s0 | nan [nan, nan] | 0 |

**INTENT-Q − base per-intent: +0.0099 [+0.0040, +0.0159], p=0.0006** (998 up / 1050 down / 0 tied of 2048).

### Pairwise lane distance — intentq

| | personalized | exploratory | trending | zeitgeist |
|---|---|---|---|---|
| personalized | 0.000 | 0.381 | 0.647 | 0.614 |
| exploratory | 0.381 | 0.000 | 0.673 | 0.635 |
| trending | 0.647 | 0.673 | 0.000 | 0.552 |
| zeitgeist | 0.614 | 0.635 | 0.552 | 0.000 |

### Pairwise lane distance — base_perintent

| | personalized | exploratory | trending | zeitgeist |
|---|---|---|---|---|
| personalized | 0.000 | 0.500 | 0.607 | 0.600 |
| exploratory | 0.500 | 0.000 | 0.616 | 0.563 |
| trending | 0.607 | 0.616 | 0.000 | 0.557 |
| zeitgeist | 0.600 | 0.563 | 0.557 | 0.000 |

### Pairwise lane distance — b2_t10_s0

| | personalized | exploratory | trending | zeitgeist |
|---|---|---|---|---|
| personalized | 0.000 | nan | nan | nan |
| exploratory | nan | 0.000 | nan | nan |
| trending | nan | nan | 0.000 | nan |
| zeitgeist | nan | nan | nan | 0.000 |

### Cosine similarity of each lane to the trained single-query arm — intentq

| lane | cos to single-query | n |
|---|---|---|
| personalized | 0.5056 | 1982 |
| exploratory | 0.4944 | 1982 |
| trending | 0.5023 | 1981 |
| zeitgeist | 0.5245 | 1982 |

### Cosine similarity of each lane to the trained single-query arm — base_perintent

| lane | cos to single-query | n |
|---|---|---|
| personalized | 0.5076 | 1981 |
| exploratory | 0.5227 | 1982 |
| trending | 0.5225 | 1972 |
| zeitgeist | 0.4929 | 1981 |

### Cosine similarity of each lane to the trained single-query arm — b2_t10_s0

| lane | cos to single-query | n |
|---|---|---|

## C2 — overlap of what the lanes actually retrieve

Jaccard of the top-k id sets and RBO(p=0.9) over the ranked prefixes, averaged over lane pairs within a sample. Low overlap = the lanes are reading different regions of the catalogue rather than resampling one.

| arm | Jaccard@10 | Jaccard@100 | RBO@100 (p=0.9) | n |
|---|---|---|---|---|
| intentq | 0.5933 | 0.9784 | 0.5912 | 12285 |
| base_perintent | 0.5979 | 0.9783 | 0.5979 | 12246 |
| b2_t10_s0 | 0.8090 | 0.9889 | 0.8495 | 12237 |

## C3 — which lane does the single query actually sit on

For each sample, the lane whose query embedding is closest to the trained single-query embedding. If one direction dominates the neighbourhood, this distribution is skewed rather than uniform — the first direct test of "the dominant intent controls the neighbourhood".

### intentq

| lane | share of samples nearest to it |
|---|---|
| personalized | 21.4% |
| exploratory | 23.1% |
| trending | 27.9% |
| zeitgeist | 27.6% |

(uniform would be 25.0% each; n=1982)

### base_perintent

| lane | share of samples nearest to it |
|---|---|
| personalized | 20.4% |
| exploratory | 27.4% |
| trending | 28.9% |
| zeitgeist | 23.3% |

(uniform would be 25.0% each; n=1982)

### b2_t10_s0

| lane | share of samples nearest to it |
|---|---|
| personalized | 100.0% |
| exploratory | 0.0% |
| trending | 0.0% |
| zeitgeist | 0.0% |

(uniform would be 25.0% each; n=1982)

## C4 — where the target sits, before and after training

Global rank of the target in **the gold lane's own list** (this row is oracle-routed on purpose: it asks what training did to that lane, not what an end-to-end system delivers). Lower is better.

| gold intent | arm | median rank | p25 | p75 | share in top-10 | share in top-100 | n |
|---|---|---|---|---|---|---|---|
| personalized | base_perintent | 5 | 2 | 14 | 68.6% | 99.2% | 512 |
| personalized | intentq | 5 | 2 | 15 | 67.2% | 98.4% | 512 |
| exploratory | base_perintent | 7 | 2 | 22 | 58.6% | 97.9% | 512 |
| exploratory | intentq | 5 | 2 | 17 | 66.0% | 98.8% | 512 |
| trending | base_perintent | 4 | 1 | 11 | 73.8% | 99.6% | 512 |
| trending | intentq | 4 | 1 | 10 | 75.4% | 100.0% | 512 |
| zeitgeist | base_perintent | 6 | 2 | 17 | 65.6% | 98.2% | 512 |
| zeitgeist | intentq | 5 | 1 | 14 | 69.7% | 98.8% | 512 |

