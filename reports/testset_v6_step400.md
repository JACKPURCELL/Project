# Test-set eval — v6-step400

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_v6_aucreward_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3773 | 0.4367 | 0.5946 | 1.000 | 65 | 512 |
| exploratory | 0.4051 | 0.4860 | 0.6335 | 1.000 | 62 | 512 |
| trending | 0.4886 | 0.5674 | 0.7158 | 1.000 | 76 | 512 |
| zeitgeist | 0.4597 | 0.5280 | 0.6654 | 0.980 | 83 | 512 |
| **MACRO (bal)** | 0.4327 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4349 | | | | | |
