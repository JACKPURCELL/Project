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
| Beauty | 3--5 | 859 | +0.0451*** | +0.0508*** | +0.0751*** | +0.1054*** |
|  | 6--10 | 739 | +0.0255*** | +0.0385*** | +0.0460*** | +0.1137*** |
|  | 11--20 | 300 | +0.0221*** | +0.0334*** | +0.0367** | +0.0983*** |
|  | 21+ | 141 | +0.0148 | +0.0281** | +0.0284 | +0.0993** |
| MIND | 3--5 | 244 | +0.0790*** | +0.0549** | +0.1107*** | +0.0041 |
|  | 6--10 | 284 | +0.0966*** | +0.0813*** | +0.0810*** | +0.0070 |
|  | 11--20 | 359 | +0.0492** | +0.0389* | +0.0543* | +0.0028 |
|  | 21+ | 948 | +0.0782*** | +0.0584*** | +0.1002*** | +0.0021 |
| Four generalisation datasets | 3--5 | 3,502 | +0.0177*** | +0.0220*** | +0.0227*** | +0.0460*** |
|  | 6--10 | 2,670 | +0.0135*** | +0.0185*** | +0.0182*** | +0.0413*** |
|  | 11--20 | 1,279 | +0.0075* | +0.0147*** | +0.0155** | +0.0519*** |
|  | 21+ | 599 | +0.0220*** | +0.0231*** | +0.0342*** | +0.0367** |
