# ours-single-query-trained-step400 — single-query, candidate-pool口径

- 2000 impressions, union target
- greedy decoding, max_tokens=384 (= training max_response_length); 40/2000 generations hit the cap
- `strict` = training reward's parser (unclosed `<answer>` scores 0); `salvaged` = query text recovered from truncated generations

| metric | strict | salvaged |
|---|---|---|
| NDCG@10 | 0.3967 | 0.4045 |
| MRR | 0.3530 | 0.3592 |
| Recall@10 | 0.6339 | 0.6483 |
| AUC | 0.6049 | 0.6054 |
| parse rate | 0.979 | 0.999 |
| mean query words | 97.8 | 100.2 |