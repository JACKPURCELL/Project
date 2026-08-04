# ESCI multi-intent test eval — raw-search-query

- mode `raw`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.5272 | 0.6124 | 0.6431 | 0.6752 | 0.439 | 0.821 | 0.925 | 1 | 1.00 | 4 | 400 |
| substitute | 0.1463 | 0.2659 | 0.3032 | 0.3518 | 0.168 | 0.621 | 0.836 | 11 | 1.00 | 4 | 400 |
| complement | 0.0859 | 0.1716 | 0.1993 | 0.2392 | 0.147 | 0.570 | 0.798 | 36 | 1.00 | 4 | 400 |
| **MACRO** | 0.2531 | 0.3500 | 0.3819 | 0.4221 | | | | | | | |
