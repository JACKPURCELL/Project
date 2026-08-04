# Amazon multi-intent test-set eval — amazon_thinking

- 512/intent, full ~43982 catalog retrieval, greedy
- Thinking: **induced**, max_tokens=2048; traces mean 658 tok (max 2048), truncated 47/2048, kept `<answer>` 1902/2048

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | rank | parse | n |
|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.0349 | 0.0530 | 0.0638 | 0.0889 | 0.061 | 0.215 | 0.410 | 998 | 0.99 | 512 |
| complementary | 0.0103 | 0.0202 | 0.0244 | 0.0446 | 0.016 | 0.086 | 0.246 | 2654 | 0.94 | 512 |
| trending | 0.0110 | 0.0184 | 0.0219 | 0.0374 | 0.023 | 0.078 | 0.201 | 8797 | 0.87 | 512 |
| brand_loyalty | 0.0479 | 0.0654 | 0.0689 | 0.0824 | 0.092 | 0.193 | 0.301 | 4110 | 0.89 | 512 |
| **MACRO** | 0.0260 | 0.0393 | 0.0447 | 0.0633 | | | | | | |