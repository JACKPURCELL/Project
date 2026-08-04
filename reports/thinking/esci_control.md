# ESCI multi-intent test eval — ESCI multi-intent step400 (control)

- mode `model`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.
- Thinking: **off**, max_tokens=384

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.5291 | 0.6122 | 0.6430 | 0.6756 | 0.442 | 0.820 | 0.924 | 1 | 1.00 | 4 | 400 |
| substitute | 0.1444 | 0.2616 | 0.3031 | 0.3498 | 0.167 | 0.626 | 0.834 | 11 | 1.00 | 5 | 400 |
| complement | 0.1192 | 0.1867 | 0.2104 | 0.2485 | 0.177 | 0.522 | 0.742 | 42 | 0.97 | 32 | 400 |
| **MACRO** | 0.2642 | 0.3535 | 0.3855 | 0.4246 | | | | | | | |
