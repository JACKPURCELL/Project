# MIND single-query under the PER-INTENT protocol — ours single-query trained (GRPO step 400)

- Checkpoint: `checkpoints/mind_single_query_multi_400step/global_step_400/actor/merged_hf`
- 512/intent balanced sample (seed 42, identical draw to `eval_candidate_aware_testset.py`), greedy, dense retrieval
- ONE query per impression from the single-query policy, scored against **each intent's own** targets and candidate pool
- greedy, max_tokens=384 (= training max_response_length); 15/1951 generations hit the cap
- `strict` = training reward's parser (unclosed `<answer>` scores 0); `salvaged` = query text recovered from truncated generations

| intent | NDCG@10 strict | NDCG@10 salvaged | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|---|
| personalized | 0.4329 | 0.4336 | 0.5092 | 0.6554 | 1.000 | 97 | 512 |
| exploratory | 0.3167 | 0.3166 | 0.4059 | 0.5265 | 1.000 | 100 | 512 |
| trending | 0.4616 | 0.4616 | 0.5602 | 0.7152 | 1.000 | 98 | 512 |
| zeitgeist | 0.4248 | 0.4364 | 0.5133 | 0.6712 | 0.967 | 98 | 512 |
| **MACRO (bal)** | **0.4090** | 0.4121 | | | | | |
| **NDCG (nat-freq wtd)** | **0.4383** | 0.4401 | | | | | |
