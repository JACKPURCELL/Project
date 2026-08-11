# Test-set eval — append

- Checkpoint: `/home/ubuntu/Project/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **off**, max_tokens=384

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.2677 | 0.3159 | 0.4060 | 0.627 | 74 | 512 |
| exploratory | 0.3557 | 0.4246 | 0.5601 | 0.848 | 79 | 512 |
| trending | 0.3697 | 0.4343 | 0.5479 | 0.744 | 85 | 512 |
| zeitgeist | 0.2719 | 0.3258 | 0.4199 | 0.600 | 104 | 512 |
| **MACRO (bal)** | 0.3162 | | | | | |
| **NDCG (nat-freq wtd)** | 0.3299 | | | | | |
