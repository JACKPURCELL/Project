# ESCI multi-intent test eval — esci-ours-step220

- mode `model`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.4569 | 0.5373 | 0.5684 | 0.6118 | 0.380 | 0.743 | 0.892 | 1 | 0.99 | 56 | 400 |
| substitute | 0.1320 | 0.2305 | 0.2638 | 0.3157 | 0.157 | 0.539 | 0.765 | 13 | 0.99 | 44 | 400 |
| complement | 0.0957 | 0.1615 | 0.1836 | 0.2256 | 0.142 | 0.473 | 0.711 | 55 | 1.00 | 59 | 400 |
| **MACRO** | 0.2282 | 0.3098 | 0.3386 | 0.3844 | | | | | | | |
