# Sonnet baseline (test set, same v3 prompts) — us.anthropic.claude-sonnet-4-6

- 512/intent balanced, greedy(temp 0), dense retrieval, SAME candidate-aware prompts as trained model

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.4093 | 0.4913 | 0.6121 | 0.936 | 34 | 512 |
| exploratory | 0.4669 | 0.5306 | 0.6659 | 0.996 | 34 | 512 |
| trending | 0.4899 | 0.5724 | 0.7212 | 1.000 | 37 | 512 |
| zeitgeist | 0.4755 | 0.5378 | 0.6790 | 1.000 | 33 | 512 |
| **MACRO (bal)** | 0.4604 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4666 | | | | | |

## vs our trained 4B policy (v3 step380, same protocol)
- Ours: pers 0.369 / expl 0.377 / tren 0.465 / zeit 0.387 / MACRO 0.399 / nat 0.412
