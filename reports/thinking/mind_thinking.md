# Test-set eval — MIND v7 step400 (thinking)

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **ON**, max_tokens=2048; traces mean 783 tok (max 2048), truncated 157/2048, kept `<answer>` 1838/2048

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3182 | 0.3581 | 0.4896 | 0.824 | 38 | 512 |
| exploratory | 0.3954 | 0.4600 | 0.6128 | 0.922 | 43 | 512 |
| trending | 0.4363 | 0.5185 | 0.6511 | 0.918 | 38 | 512 |
| zeitgeist | 0.4022 | 0.4613 | 0.5752 | 0.887 | 41 | 512 |
| **MACRO (bal)** | 0.3880 | | | | | |
| **NDCG (nat-freq wtd)** | 0.3998 | | | | | |
