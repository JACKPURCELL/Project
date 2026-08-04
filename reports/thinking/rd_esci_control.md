# ESCI multi-intent test eval — esci_control

- mode `model`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.
- Thinking: **off**, max_tokens=384

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.5290 | 0.6128 | 0.6433 | 0.6757 | 0.441 | 0.821 | 0.924 | 1 | 1.00 | 4 | 400 |
| substitute | 0.1447 | 0.2617 | 0.3027 | 0.3499 | 0.168 | 0.625 | 0.834 | 11 | 1.00 | 5 | 400 |
| complement | 0.1182 | 0.1916 | 0.2168 | 0.2540 | 0.178 | 0.552 | 0.765 | 34 | 1.00 | 34 | 400 |
| **MACRO** | 0.2640 | 0.3554 | 0.3876 | 0.4265 | | | | | | | |
