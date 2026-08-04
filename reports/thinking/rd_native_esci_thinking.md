# ESCI multi-intent test eval — native_esci_thinking

- mode `model`, 200 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.
- Thinking: **native**, max_tokens=8192; traces mean 5391 tok (max 8192), truncated 46/600, kept `<answer>` 580/600

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.3890 | 0.4569 | 0.4825 | 0.5106 | 0.312 | 0.621 | 0.723 | 2 | 0.82 | 20 | 200 |
| substitute | 0.1243 | 0.2044 | 0.2380 | 0.2946 | 0.115 | 0.479 | 0.718 | 21 | 0.98 | 52 | 200 |
| complement | 0.1216 | 0.1726 | 0.1874 | 0.2296 | 0.163 | 0.406 | 0.637 | 72 | 0.99 | 50 | 200 |
| **MACRO** | 0.2116 | 0.2780 | 0.3026 | 0.3449 | | | | | | | |
