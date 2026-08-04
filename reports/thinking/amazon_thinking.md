# Amazon multi-intent test-set eval — Amazon multi-intent step400 (thinking)

- 512/intent, full ~43982 catalog retrieval, greedy
- Thinking: **ON**, max_tokens=2048; traces mean 658 tok (max 2048), truncated 47/2048, kept `<answer>` 1902/2048

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | rank | parse | n |
|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.0349 | 0.0530 | 0.0638 | 0.0889 | 0.061 | 0.215 | 0.410 | 1004 | 0.99 | 512 |
| complementary | 0.0102 | 0.0198 | 0.0246 | 0.0445 | 0.016 | 0.088 | 0.246 | 2652 | 0.94 | 512 |
| trending | 0.0110 | 0.0184 | 0.0219 | 0.0374 | 0.023 | 0.078 | 0.201 | 8792 | 0.87 | 512 |
| brand_loyalty | 0.0485 | 0.0654 | 0.0689 | 0.0824 | 0.094 | 0.193 | 0.301 | 4087 | 0.89 | 512 |
| **MACRO** | 0.0261 | 0.0392 | 0.0448 | 0.0633 | | | | | | |