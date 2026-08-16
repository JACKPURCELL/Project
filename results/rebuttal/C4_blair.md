# Amazon-C4 through BLAIR-large, Rec-R1's held-out domains (1,722 queries)

NDCG@100 x100, the metric and cutoff Rec-R1 reports. Four domains held out; the catalogue is the full 1,058,417 items; documents are the dataset's own `metadata` field unmodified.


## Pipeline check — our raw query vs their published baseline

| | Video Games | Baby | Office | Sports |
|---|---|---|---|---|
| **ours: raw query** | 25.55 | 23.34 | 19.96 | 25.80 |
| Rec-R1 paper: BLAIR-large baseline | 24.86 | 22.44 | 18.92 | 24.54 |
| difference | +0.69 | +0.90 | +1.04 | +1.26 |

These two rows are the same quantity computed twice. A large gap means our index, pooling or document format differs from theirs, and every row below inherits that error.


## All arms, per domain

| arm | Video Games | Baby | Office | Sports | all |
|---|---|---|---|---|---|
| raw query (= their baseline) | 25.55 | 23.34 | 19.96 | 25.80 | 23.47 |
| review rewrite, 1 query (their method) | 20.45 | 22.54 | 19.55 | 23.85 | 21.92 |
| listing rewrite, 1 query | 17.33 | 19.31 | 16.99 | 20.26 | 18.77 |
| **review, 4 lanes fused (ours)** | 23.17 | 23.88 | 21.39 | 24.02 | 23.04 |
| **listing, 3 lanes fused (ours)** | 22.21 | 22.44 | 18.74 | 22.81 | 21.34 |
| _Rec-R1 paper: BLAIR-large (raw query)_ | _24.86_ | _22.44_ | _18.92_ | _24.54_ | _—_ |
| _Rec-R1 paper: Rec-R1-3B + BLAIR-large_ | _26.51_ | _27.04_ | _23.10_ | _27.40_ | _—_ |

## Paired bootstrap vs the raw query, all four domains pooled

| arm | Δ NDCG@100 x100 | 95% CI | p |
|---|---|---|---|
| review rewrite, 1 query (their method) | -1.54 | [-2.49, -0.59] | 0.0012 |
| listing rewrite, 1 query | -4.69 | [-5.70, -3.69] | 0.0000 |
| **review, 4 lanes fused (ours)** | -0.42 | [-1.31, +0.44] | 0.3436 |
| **listing, 3 lanes fused (ours)** | -2.13 | [-3.04, -1.21] | 0.0000 |
