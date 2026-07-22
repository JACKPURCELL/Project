# Test-set eval — v7-step400

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.4042 | 0.4831 | 0.6149 | 0.957 | 56 | 512 |
| exploratory | 0.4171 | 0.5024 | 0.6481 | 1.000 | 59 | 512 |
| trending | 0.4860 | 0.5640 | 0.7265 | 1.000 | 57 | 512 |
| zeitgeist | 0.4430 | 0.5085 | 0.6820 | 0.986 | 65 | 512 |
| **MACRO (bal)** | 0.4376 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4548 | | | | | |
