# Test-set eval — noreader

- Checkpoint: `/home/ubuntu/Project/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **off**, max_tokens=384

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3973 | 0.4821 | 0.6266 | 1.000 | 47 | 512 |
| exploratory | 0.4050 | 0.5068 | 0.6383 | 1.000 | 58 | 512 |
| trending | 0.4696 | 0.5433 | 0.6915 | 1.000 | 48 | 512 |
| zeitgeist | 0.4320 | 0.4992 | 0.6579 | 0.967 | 59 | 512 |
| **MACRO (bal)** | 0.4260 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4418 | | | | | |
