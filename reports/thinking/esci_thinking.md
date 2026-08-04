# ESCI multi-intent test eval — ESCI multi-intent step400 (thinking)

- mode `model`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.
- Thinking: **ON**, max_tokens=2048; traces mean 393 tok (max 2048), truncated 7/1200, kept `<answer>` 1078/1200

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.4064 | 0.4734 | 0.4962 | 0.5223 | 0.342 | 0.636 | 0.722 | 2 | 0.79 | 5 | 400 |
| substitute | 0.1336 | 0.2355 | 0.2714 | 0.3230 | 0.149 | 0.550 | 0.782 | 14 | 0.98 | 29 | 400 |
| complement | 0.1185 | 0.1665 | 0.1872 | 0.2224 | 0.160 | 0.424 | 0.628 | 78 | 0.91 | 42 | 400 |
| **MACRO** | 0.2195 | 0.2918 | 0.3183 | 0.3559 | | | | | | | |
