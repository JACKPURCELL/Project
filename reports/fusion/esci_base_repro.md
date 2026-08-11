# ESCI multi-intent test eval — ESCI base zero-shot REPRO

- mode `model`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.
- Thinking: **off**, max_tokens=384

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.3969 | 0.4766 | 0.5097 | 0.5554 | 0.324 | 0.689 | 0.844 | 2 | 0.97 | 48 | 400 |
| substitute | 0.1300 | 0.2060 | 0.2419 | 0.2971 | 0.143 | 0.476 | 0.719 | 20 | 0.99 | 50 | 400 |
| complement | 0.0882 | 0.1356 | 0.1553 | 0.1954 | 0.129 | 0.385 | 0.611 | 98 | 1.00 | 48 | 400 |
| **MACRO** | 0.2050 | 0.2728 | 0.3023 | 0.3493 | | | | | | | |
