# Amazon multi-intent test-set eval — Amazon zero-shot (instruct)

- 256/intent, full ~43982 catalog retrieval, greedy
- Thinking: **off**, max_tokens=384

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | rank | parse | n |
|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.0150 | 0.0322 | 0.0398 | 0.0707 | 0.031 | 0.156 | 0.395 | 1176 | 1.00 | 256 |
| complementary | 0.0053 | 0.0120 | 0.0132 | 0.0236 | 0.008 | 0.047 | 0.129 | 6035 | 1.00 | 256 |
| trending | 0.0041 | 0.0120 | 0.0146 | 0.0271 | 0.008 | 0.059 | 0.156 | 9200 | 1.00 | 256 |
| brand_loyalty | 0.0449 | 0.0593 | 0.0662 | 0.0725 | 0.090 | 0.195 | 0.246 | 5412 | 1.00 | 256 |
| **MACRO** | 0.0173 | 0.0289 | 0.0334 | 0.0485 | | | | | | |