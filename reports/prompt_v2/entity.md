# Test-set eval — entity

- Checkpoint: `/home/ubuntu/Project/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **off**, max_tokens=384

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3950 | 0.4667 | 0.6224 | 1.000 | 45 | 512 |
| exploratory | 0.4036 | 0.4932 | 0.6318 | 1.000 | 54 | 512 |
| trending | 0.4747 | 0.5627 | 0.7118 | 1.000 | 52 | 512 |
| zeitgeist | 0.4291 | 0.5114 | 0.6709 | 0.967 | 59 | 512 |
| **MACRO (bal)** | 0.4256 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4435 | | | | | |
