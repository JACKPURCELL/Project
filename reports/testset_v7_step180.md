# Test-set eval — v7-step180

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_180/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3338 | 0.4172 | 0.5135 | 0.809 | 61 | 512 |
| exploratory | 0.3793 | 0.4608 | 0.6089 | 1.000 | 61 | 512 |
| trending | 0.4677 | 0.5494 | 0.6875 | 1.000 | 73 | 512 |
| zeitgeist | 0.4056 | 0.5168 | 0.6536 | 0.998 | 78 | 512 |
| **MACRO (bal)** | 0.3966 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4197 | | | | | |
