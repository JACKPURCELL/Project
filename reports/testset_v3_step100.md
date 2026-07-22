# Test-set eval — v3-step100

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_session_v3_400step/global_step_100/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3656 | 0.4341 | 0.5832 | 0.998 | 45 | 512 |
| exploratory | 0.3608 | 0.4495 | 0.5913 | 1.000 | 46 | 512 |
| trending | 0.4574 | 0.5477 | 0.6901 | 1.000 | 42 | 512 |
| zeitgeist | 0.3760 | 0.4508 | 0.6198 | 0.996 | 54 | 512 |
| **MACRO (bal)** | 0.3900 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4050 | | | | | |
