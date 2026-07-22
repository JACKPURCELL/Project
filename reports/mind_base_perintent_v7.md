# Test-set eval — mind-base-perintent

- Checkpoint: `Qwen/Qwen3-4B-Instruct-2507`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.4220 | 0.5054 | 0.6374 | 1.000 | 55 | 512 |
| exploratory | 0.3467 | 0.4209 | 0.5632 | 1.000 | 65 | 512 |
| trending | 0.4590 | 0.5341 | 0.6968 | 0.996 | 69 | 512 |
| zeitgeist | 0.3780 | 0.4631 | 0.6107 | 0.967 | 76 | 512 |
| **MACRO (bal)** | 0.4014 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4298 | | | | | |
