# ESCI multi-intent test eval — ESCI zero-shot (thinking)

- mode `model`, 200 test queries x 3 intents, full 205,594-product catalog, greedy decoding
- NDCG@k: binary relevance over the human-labelled positives of THAT intent (other intents' products are negatives). Recall@k: fraction of that intent's positives in top-k.
- Thinking: **native**, max_tokens=8192; traces mean 5361 tok (max 8192), truncated 44/600, kept `<answer>` 573/600

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | best rank (med) | parse | words | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 0.3891 | 0.4618 | 0.4884 | 0.5127 | 0.316 | 0.637 | 0.720 | 2 | 0.82 | 17 | 200 |
| substitute | 0.1031 | 0.1807 | 0.2188 | 0.2748 | 0.106 | 0.471 | 0.705 | 26 | 0.97 | 52 | 200 |
| complement | 0.1084 | 0.1545 | 0.1741 | 0.2172 | 0.137 | 0.394 | 0.631 | 93 | 0.99 | 49 | 200 |
| **MACRO** | 0.2002 | 0.2657 | 0.2937 | 0.3349 | | | | | | | |
