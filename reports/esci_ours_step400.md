# ESCI multi-intent test eval — esci-ours-step400

- mode `model`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.5287 | 0.6121 | 0.6427 | 0.6755 | 0.441 | 0.820 | 0.925 | 1 | 1.00 | 4 | 400 |
| substitute | 0.1455 | 0.2630 | 0.3038 | 0.3504 | 0.169 | 0.628 | 0.836 | 11 | 1.00 | 5 | 400 |
| complement | 0.1188 | 0.1902 | 0.2156 | 0.2542 | 0.181 | 0.546 | 0.771 | 36 | 1.00 | 34 | 400 |
| **MACRO** | 0.2644 | 0.3551 | 0.3874 | 0.4267 | | | | | | | |
