# ESCI multi-intent test eval — ESCI zero-shot (instruct)

- mode `model`, 200 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.
- Thinking: **off**, max_tokens=384

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.3739 | 0.4660 | 0.5026 | 0.5433 | 0.291 | 0.691 | 0.828 | 2 | 0.99 | 47 | 200 |
| substitute | 0.1228 | 0.1972 | 0.2390 | 0.2927 | 0.130 | 0.498 | 0.724 | 28 | 1.00 | 49 | 200 |
| complement | 0.1083 | 0.1568 | 0.1760 | 0.2182 | 0.152 | 0.401 | 0.632 | 68 | 0.99 | 47 | 200 |
| **MACRO** | 0.2017 | 0.2733 | 0.3058 | 0.3514 | | | | | | | |
