# Test-set eval — v3-step380

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_session_v3_400step/global_step_380/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3694 | 0.4235 | 0.5888 | 1.000 | 34 | 512 |
| exploratory | 0.3767 | 0.4417 | 0.6131 | 1.000 | 33 | 512 |
| trending | 0.4645 | 0.5512 | 0.6953 | 1.000 | 24 | 512 |
| zeitgeist | 0.3868 | 0.4777 | 0.6120 | 1.000 | 37 | 512 |
| **MACRO (bal)** | 0.3994 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4117 | | | | | |
