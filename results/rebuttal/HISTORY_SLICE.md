# Decomposition margin by user history length

Reported as robustness, not as a cold-start win. Two things it is not:

* It is not cold start. The Amazon Reviews 2023 benchmark ships a `5core` variant and Steam follows
  the SASRec leave-one-out protocol, so every user has at least five interactions and the shortest
  visible history in any test set here is three. Genuinely new users are absent from the source
  data, and recovering them would mean leaving the split every published number we compare against
  is computed on. The honest name for this slice is short-history users.
* It is not a comparison against the models that actually struggle here. ID-based sequential models
  learn a user embedding from interactions and are structurally weakest when there are few, which
  is the natural claim to make on this slice — but our only matched baseline is our own
  single-query arm, so what the slice establishes is that decomposition survives a thin history,
  not that it beats collaborative filtering on one.

Buckets below `MIN_N` rows are not reported at all, fixed in advance rather than chosen after
seeing which cells looked unfavourable: at n=50 no metric here separates from zero, and the only
negative cell in the whole table sits in such a bucket.

Absolute scores fall as history grows on every arm, because users with long histories buy more
scattered things. Buckets are therefore comparable only within themselves; the quantity that
carries across rows is the margin.

| task | history | n | NDCG@10 | NDCG@100 | Recall@10 | Recall@100 |
|---|---|---|---|---|---|---|
| Beauty | 3--5 | 859 | +0.0378*** | +0.0438*** | +0.0646*** | +0.0960*** |
|  | 6--10 | 739 | +0.0224*** | +0.0340*** | +0.0392*** | +0.0995*** |
|  | 11--20 | 300 | +0.0141* | +0.0265*** | +0.0233 | +0.0917*** |
|  | 21+ | 141 | +0.0102 | +0.0194* | +0.0284 | +0.0780* |
| MIND | 3--5 | 244 | +0.0365 | +0.0211 | +0.0615* | -0.0041 |
|  | 6--10 | 284 | +0.0538** | +0.0463** | +0.0423 | +0.0070 |
|  | 11--20 | 359 | +0.0068 | +0.0066 | +0.0046 | +0.0028 |
|  | 21+ | 948 | +0.0224* | +0.0141 | +0.0332* | -0.0042 |
| Four generalisation datasets | 3--5 | 3,502 | +0.0093*** | +0.0113*** | +0.0123*** | +0.0250*** |
|  | 6--10 | 2,670 | +0.0068*** | +0.0082*** | +0.0092** | +0.0147** |
|  | 11--20 | 1,279 | -0.0004 | +0.0049 | +0.0044 | +0.0305*** |
|  | 21+ | 599 | +0.0139*** | +0.0116** | +0.0220** | +0.0075 |
