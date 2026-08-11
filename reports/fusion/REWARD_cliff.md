# The NDCG@k cliff across the three datasets

Reward = `0.6*NDCG@k + 0.4*(1-(rank-1)/(N-1))`. The cliff at rank k is worth
`0.6/log2(k+1)`; one ordinary rank is worth `0.4/(N-1)`.

| dataset | k | pool N | median rank | rows inside top-k | cliff | one rank | **cliff = how many ranks** |
|---|---|---|---|---|---|---|---|
| **MIND** | 10 | 39 | 5 | 67.3% | 0.1734 | 1.06e-02 | **16** |
| **ESCI** | 500 | 205,594 | 40 | 83.6% | 0.0669 | 1.95e-06 | **34,385** |
| **Amazon** | 500 | 43,982 | 2,163 | 33.1% | 0.0669 | 9.09e-06 | **7,356** |

## If the reward used NDCG@10 (the reported metric) instead

| dataset | rows with target in top-10 | rows where NDCG@10 == 0 for any query |
|---|---|---|
| MIND | 67.3% | **32.7%** |
| ESCI | 26.2% | **73.8%** |
| Amazon | 7.0% | **93.0%** |

## Which term actually produces the reward spread

Standard deviation of each term across rows, under the trained policy's own rank
distribution. A term with near-zero spread contributes no gradient no matter its weight.

| dataset | sd of 0.6*NDCG@k | sd of 0.4*global-rank | NDCG term is live on |
|---|---|---|---|
| MIND | 0.2276 | 0.2268 | 67.3% of rows |
| ESCI | 0.1371 | 0.0162 | 83.6% of rows |
| Amazon | 0.0962 | 0.1049 | 33.1% of rows |
