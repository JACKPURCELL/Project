# Test-set eval — MIND zero-shot (thinking)

- Checkpoint: `Qwen/Qwen3-4B-Thinking-2507`
- Natural-distribution test, 256/intent balanced sample, greedy, dense retrieval
- Thinking: **native**, max_tokens=8192; traces mean 7729 tok (max 8192), truncated 831/1024, kept `<answer>` 661/1024

| intent | NDCG@10 | Recall@5 | Recall@10 | parse | qlen | n |
|---|---|---|---|---|---|---|
| personalized | 0.0120 | 0.0156 | 0.0195 | 0.027 | 45 | 256 |
| exploratory | 0.1794 | 0.2051 | 0.2285 | 0.344 | 83 | 256 |
| trending | 0.0971 | 0.1172 | 0.1426 | 0.176 | 71 | 256 |
| zeitgeist | 0.1040 | 0.1074 | 0.1445 | 0.223 | 78 | 256 |
| **MACRO (bal)** | 0.0981 | | | | | |
| **NDCG (nat-freq wtd)** | 0.0839 | | | | | |
