# Test-set eval — mind_thinking

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **induced**, max_tokens=2048; traces mean 783 tok (max 2048), truncated 157/2048, kept `<answer>` 1838/2048

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3182 | 0.3591 | 0.4896 | 0.824 | 38 | 512 |
| exploratory | 0.3948 | 0.4609 | 0.6108 | 0.922 | 43 | 512 |
| trending | 0.4359 | 0.5175 | 0.6501 | 0.918 | 38 | 512 |
| zeitgeist | 0.4017 | 0.4583 | 0.5742 | 0.887 | 41 | 512 |
| **MACRO (bal)** | 0.3877 | | | | | |
| **NDCG (nat-freq wtd)** | 0.3995 | | | | | |
