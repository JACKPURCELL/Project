# ESCI multi-intent test eval — esci_thinking

- mode `model`, 400 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.
- Thinking: **induced**, max_tokens=2048; traces mean 393 tok (max 2048), truncated 7/1200, kept `<answer>` 1078/1200

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.4064 | 0.4733 | 0.4965 | 0.5223 | 0.342 | 0.637 | 0.722 | 2 | 0.79 | 5 | 400 |
| substitute | 0.1333 | 0.2352 | 0.2710 | 0.3226 | 0.149 | 0.550 | 0.782 | 14 | 0.98 | 29 | 400 |
| complement | 0.1194 | 0.1669 | 0.1870 | 0.2226 | 0.163 | 0.423 | 0.629 | 78 | 0.91 | 42 | 400 |
| **MACRO** | 0.2197 | 0.2918 | 0.3182 | 0.3558 | | | | | | | |
