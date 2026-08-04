# ESCI multi-intent test eval — base-4B-single-query

- mode `single`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.3799 | 0.4573 | 0.4896 | 0.5354 | 0.314 | 0.667 | 0.818 | 2 | 0.96 | 57 | 400 |
| substitute | 0.1279 | 0.2231 | 0.2588 | 0.3057 | 0.142 | 0.526 | 0.734 | 18 | 0.96 | 57 | 400 |
| complement | 0.0520 | 0.1096 | 0.1379 | 0.1802 | 0.084 | 0.414 | 0.654 | 84 | 0.96 | 57 | 400 |
| **MACRO** | 0.1866 | 0.2634 | 0.2954 | 0.3404 | | | | | | | |
