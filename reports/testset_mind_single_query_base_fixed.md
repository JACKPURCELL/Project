# base-4B-single-query — single-query, candidate-pool口径

- 2000 impressions, union target
- greedy decoding, max_tokens=384 (= training max_response_length); 16/2000 generations hit the cap
- `strict` = training reward's parser (unclosed `<answer>` scores 0); `salvaged` = query text recovered from truncated generations

| metric | strict | salvaged |
|---|---|---|
| NDCG@10 | 0.3874 | 0.3903 |
| MRR | 0.3433 | 0.3457 |
| Recall@10 | 0.6230 | 0.6278 |
| AUC | 0.5908 | 0.5897 |
| parse rate | 0.992 | 1.000 |
| mean query words | 70.6 | 71.8 |