# Test-set eval — v4stable-step240

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_session_v4stable_400step/global_step_240/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3773 | 0.4352 | 0.5966 | 1.000 | 59 | 512 |
| exploratory | 0.3552 | 0.4315 | 0.5713 | 1.000 | 64 | 512 |
| trending | 0.4507 | 0.5530 | 0.6914 | 1.000 | 57 | 512 |
| zeitgeist | 0.3920 | 0.4800 | 0.6432 | 0.992 | 72 | 512 |
| **MACRO (bal)** | 0.3938 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4085 | | | | | |
