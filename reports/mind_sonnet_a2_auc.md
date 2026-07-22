# Sonnet A2-口径 AUC (union target, full pool)

- 500 impressions | metrics aligned to MIND (AUC/MRR/nDCG@5/nDCG@10)

| model | AUC | MRR | nDCG@5 | NDCG@10 |
|---|---|---|---|---|
| Sonnet multi (4-query max-pool) | 0.6346 | 0.3562 | 0.3545 | 0.4045 |
| Sonnet single (1 query) | 0.6128 | 0.3423 | 0.3370 | 0.3881 |

Reference (base A2 run, 600 impr): v5 multi AUC 0.6314 / base-single AUC 0.5980.
