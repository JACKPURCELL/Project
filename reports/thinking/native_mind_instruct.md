# Test-set eval — MIND zero-shot (instruct)

- Checkpoint: `Qwen/Qwen3-4B-Instruct-2507`
- Natural-distribution test, 256/intent balanced sample, greedy, dense retrieval
- Thinking: **off**, max_tokens=384

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.3869 | 0.4561 | 0.6302 | 0.996 | 57 | 256 |
| exploratory | 0.3575 | 0.4382 | 0.5755 | 0.996 | 65 | 256 |
| trending | 0.4623 | 0.5320 | 0.6949 | 0.980 | 66 | 256 |
| zeitgeist | 0.3672 | 0.4355 | 0.5889 | 0.930 | 74 | 256 |
| **MACRO (bal)** | 0.3935 | | | | | |
| **NDCG (nat-freq wtd)** | 0.4224 | | | | | |
