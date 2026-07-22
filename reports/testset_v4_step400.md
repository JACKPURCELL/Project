# Test-set eval — v4stable-step400

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_session_v4stable_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3695 | 0.4293 | 0.5844 | 0.998 | 61 | 512 |
| exploratory | 0.3473 | 0.4209 | 0.5632 | 1.000 | 65 | 512 |
| trending | 0.4426 | 0.5257 | 0.6833 | 0.998 | 61 | 512 |
| zeitgeist | 0.3843 | 0.4723 | 0.6305 | 0.998 | 74 | 512 |
| **MACRO (bal)** | 0.3859 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4005 | | | | | |
