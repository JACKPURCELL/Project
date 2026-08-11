# Test-set eval — prose

- Checkpoint: `/home/ubuntu/Project/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Natural-distribution test, 512/intent balanced sample, greedy, dense retrieval
- Thinking: **off**, max_tokens=384

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3447 | 0.4147 | 0.5275 | 0.852 | 54 | 512 |
| exploratory | 0.4136 | 0.5054 | 0.6523 | 1.000 | 60 | 512 |
| trending | 0.4825 | 0.5625 | 0.7111 | 1.000 | 57 | 512 |
| zeitgeist | 0.4487 | 0.5358 | 0.6929 | 0.994 | 67 | 512 |
| **MACRO (bal)** | 0.4224 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4392 | | | | | |
