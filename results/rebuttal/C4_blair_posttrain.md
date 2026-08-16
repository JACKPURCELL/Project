# Amazon-C4 after training — BLAIR-large, Rec-R1's held-out domains (1,722 queries)

NDCG@100 x100. Cross-domain split: trained on the other 27 categories, tested only on these four.


| arm | Video Games | Baby | Office | Sports | all |
|---|---|---|---|---|---|
| raw query (their baseline) | 25.55 | 23.34 | 19.96 | 25.80 | 23.47 |
| their method: 1 review rewrite (zero-shot) | 20.45 | 22.54 | 19.55 | 23.85 | 21.92 |
| raw + their rewrite | 24.21 | 24.13 | 21.76 | 26.61 | 24.42 |
| ours: 4 lanes, zero-shot | 23.17 | 23.88 | 21.39 | 24.02 | 23.04 |
| **ours: 4 lanes, TRAINED** | 27.82 | 24.74 | 23.23 | 27.93 | 25.89 |
| **raw + ours TRAINED** | 27.97 | 24.76 | 23.21 | 27.87 | 25.87 |
| _Rec-R1 paper: BLAIR-large (raw query)_ | _24.86_ | _22.44_ | _18.92_ | _24.54_ | _—_ |
| _Rec-R1 paper: Rec-R1-3B + BLAIR-large_ | _26.51_ | _27.04_ | _23.10_ | _27.40_ | _—_ |

## Paired bootstrap (10,000 resamples, all four domains pooled)

| comparison | Δ NDCG@100 x100 | 95% CI | p |
|---|---|---|---|
| **ours: 4 lanes, TRAINED** vs raw query (their baseline) | +2.42 | [+1.61, +3.23] | 0.0000 |
| **ours: 4 lanes, TRAINED** vs ours: 4 lanes, zero-shot | +2.84 | [+2.10, +3.61] | 0.0000 |
| **ours: 4 lanes, TRAINED** vs their method: 1 review rewrite (zero-shot) | +3.97 | [+3.11, +4.84] | 0.0000 |
| **raw + ours TRAINED** vs raw + their rewrite | +1.45 | [+0.79, +2.12] | 0.0000 |
| **raw + ours TRAINED** vs raw query (their baseline) | +2.40 | [+1.70, +3.12] | 0.0000 |

## Per lane, trained vs zero-shot

| lane | zero-shot | trained | parse (trained) |
|---|---|---|---|
| rev_use | 20.89 | 24.86 | 1.000 |
| rev_problem | 21.60 | 24.87 | 1.000 |
| rev_spec | 19.69 | 24.35 | 1.000 |
| rev_compare | 22.56 | 24.85 | 1.000 |
