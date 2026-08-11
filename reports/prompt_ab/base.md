# Test-set eval — base

- Checkpoint: `/home/ubuntu/Project/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **off**, max_tokens=384

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.4048 | 0.4831 | 0.6169 | 0.957 | 56 | 512 |
| exploratory | 0.4170 | 0.5005 | 0.6481 | 1.000 | 59 | 512 |
| trending | 0.4861 | 0.5640 | 0.7265 | 1.000 | 57 | 512 |
| zeitgeist | 0.4429 | 0.5085 | 0.6820 | 0.986 | 65 | 512 |
| **MACRO (bal)** | 0.4377 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4550 | | | | | |
