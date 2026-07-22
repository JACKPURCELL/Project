# Test-set eval — v5-step400

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_session_v5_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3713 | 0.4323 | 0.6055 | 1.000 | 39 | 512 |
| exploratory | 0.4014 | 0.4668 | 0.6222 | 1.000 | 41 | 512 |
| trending | 0.4751 | 0.5517 | 0.6994 | 1.000 | 35 | 512 |
| zeitgeist | 0.4665 | 0.4972 | 0.6442 | 0.965 | 36 | 512 |
| **MACRO (bal)** | 0.4286 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4273 | | | | | |
