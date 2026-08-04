# ESCI multi-intent test eval — native_esci_instruct

- mode `model`, 200 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.
- Thinking: **off**, max_tokens=384

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.3614 | 0.4520 | 0.4867 | 0.5267 | 0.283 | 0.679 | 0.815 | 2 | 0.98 | 47 | 200 |
| substitute | 0.1226 | 0.2036 | 0.2431 | 0.2961 | 0.122 | 0.506 | 0.728 | 27 | 1.00 | 49 | 200 |
| complement | 0.1168 | 0.1660 | 0.1851 | 0.2281 | 0.154 | 0.404 | 0.638 | 71 | 0.99 | 48 | 200 |
| **MACRO** | 0.2003 | 0.2739 | 0.3050 | 0.3503 | | | | | | | |
