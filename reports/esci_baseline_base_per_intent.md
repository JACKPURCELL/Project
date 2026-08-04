# ESCI multi-intent test eval — base-4B-per-intent

- mode `model`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.3978 | 0.4789 | 0.5130 | 0.5568 | 0.326 | 0.694 | 0.840 | 2 | 0.97 | 47 | 400 |
| substitute | 0.1224 | 0.2052 | 0.2386 | 0.2929 | 0.134 | 0.473 | 0.711 | 18 | 0.99 | 50 | 400 |
| complement | 0.0965 | 0.1434 | 0.1623 | 0.2027 | 0.142 | 0.389 | 0.621 | 94 | 1.00 | 48 | 400 |
| **MACRO** | 0.2056 | 0.2758 | 0.3046 | 0.3508 | | | | | | | |
