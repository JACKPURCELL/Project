# Test-set eval — base

- Checkpoint: `/home/ubuntu/Project/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **off**, max_tokens=384

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.4132 | 0.4808 | 0.6240 | 1.000 | 51 | 512 |
| exploratory | 0.4110 | 0.4997 | 0.6501 | 1.000 | 59 | 512 |
| trending | 0.4836 | 0.5650 | 0.7187 | 1.000 | 57 | 512 |
| zeitgeist | 0.4465 | 0.5241 | 0.6810 | 0.998 | 65 | 512 |
| **MACRO (bal)** | 0.4386 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4557 | | | | | |
