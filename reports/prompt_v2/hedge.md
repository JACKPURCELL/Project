# Test-set eval — hedge

- Checkpoint: `/home/ubuntu/Project/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **off**, max_tokens=384

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.4060 | 0.4763 | 0.6270 | 1.000 | 50 | 512 |
| exploratory | 0.4021 | 0.4896 | 0.6375 | 1.000 | 58 | 512 |
| trending | 0.4863 | 0.5771 | 0.7157 | 1.000 | 56 | 512 |
| zeitgeist | 0.4463 | 0.5251 | 0.6790 | 0.998 | 63 | 512 |
| **MACRO (bal)** | 0.4352 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4547 | | | | | |
