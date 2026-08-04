# Test-set eval — mind_control

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **off**, max_tokens=384

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.4113 | 0.4834 | 0.6240 | 0.998 | 51 | 512 |
| exploratory | 0.4123 | 0.5020 | 0.6491 | 1.000 | 59 | 512 |
| trending | 0.4869 | 0.5637 | 0.7269 | 1.000 | 57 | 512 |
| zeitgeist | 0.4483 | 0.5192 | 0.6868 | 0.994 | 65 | 512 |
| **MACRO (bal)** | 0.4397 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4574 | | | | | |
