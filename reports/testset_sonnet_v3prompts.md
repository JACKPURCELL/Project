# Sonnet baseline (test set, same v3 prompts) — us.anthropic.claude-sonnet-4-6

- 512/intent balanced, greedy(temp 0), dense retrieval, SAME candidate-aware prompts as trained model

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3635 | 0.4323 | 0.5869 | 0.986 | 33 | 512 |
| exploratory | 0.4588 | 0.5169 | 0.6649 | 0.998 | 34 | 512 |
| trending | 0.4657 | 0.5457 | 0.6919 | 1.000 | 35 | 512 |
| zeitgeist | 0.3498 | 0.4316 | 0.6003 | 1.000 | 29 | 512 |
| **MACRO (bal)** | 0.4094 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4105 | | | | | |

## vs our trained 4B policy (v3 step380, same protocol)
- Ours: pers 0.369 / expl 0.377 / tren 0.465 / zeit 0.387 / MACRO 0.399 / nat 0.412
