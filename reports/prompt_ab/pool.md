# Test-set eval — pool

- Checkpoint: `/home/ubuntu/Project/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **off**, max_tokens=384

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3787 | 0.4392 | 0.5921 | 0.930 | 55 | 512 |
| exploratory | 0.4115 | 0.4964 | 0.6475 | 1.000 | 61 | 512 |
| trending | 0.4801 | 0.5625 | 0.7176 | 1.000 | 57 | 512 |
| zeitgeist | 0.4335 | 0.5104 | 0.6774 | 0.967 | 67 | 512 |
| **MACRO (bal)** | 0.4259 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4437 | | | | | |
