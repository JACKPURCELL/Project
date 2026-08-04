# MIND single-query under the PER-INTENT protocol — base single-query (untrained)

- Checkpoint: `Qwen/Qwen3-4B-Instruct-2507`
- 512/intent balanced sample (seed 42, identical draw to `eval_candidate_aware_testset.py`), greedy, dense retrieval
- ONE query per impression from the single-query policy, scored against **each intent's own** targets and candidate pool
- greedy, max_tokens=384 (= training max_response_length); 16/1951 generations hit the cap
- `strict` = training reward's parser (unclosed `<answer>` scores 0); `salvaged` = query text recovered from truncated generations

| intent | NDCG@10 strict | NDCG@10 salvaged | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|---|
| personalized | 0.3788 | 0.3795 | 0.4342 | 0.5975 | 1.000 | 68 | 512 |
| exploratory | 0.3191 | 0.3192 | 0.3732 | 0.5363 | 1.000 | 69 | 512 |
| trending | 0.4337 | 0.4339 | 0.5243 | 0.6999 | 1.000 | 74 | 512 |
| zeitgeist | 0.3963 | 0.4175 | 0.4616 | 0.6240 | 0.961 | 71 | 512 |
| **MACRO (bal)** | **0.3819** | 0.3875 | | | | | |
| **NDCG (nat-freq wtd)** | **0.4063** | 0.4096 | | | | | |
