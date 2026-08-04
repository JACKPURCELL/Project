# ESCI multi-intent test eval — esci-trained-single-step400

- mode `single`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.4757 | 0.5636 | 0.5955 | 0.6346 | 0.392 | 0.774 | 0.905 | 1 | 1.00 | 70 | 400 |
| substitute | 0.1333 | 0.2469 | 0.2834 | 0.3335 | 0.152 | 0.587 | 0.808 | 14 | 1.00 | 70 | 400 |
| complement | 0.0781 | 0.1478 | 0.1785 | 0.2195 | 0.140 | 0.527 | 0.759 | 50 | 1.00 | 70 | 400 |
| **MACRO** | 0.2290 | 0.3194 | 0.3524 | 0.3959 | | | | | | | |
