# Amazon multi-intent test-set eval — Amazon multi-intent step400 (control)

- 512/intent, full ~43982 catalog retrieval, greedy
- Thinking: **off**, max_tokens=384

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | rank | parse | n |
|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.0312 | 0.0451 | 0.0545 | 0.0799 | 0.061 | 0.184 | 0.383 | 1405 | 1.00 | 512 |
| complementary | 0.0303 | 0.0410 | 0.0506 | 0.0702 | 0.061 | 0.172 | 0.324 | 1664 | 1.00 | 512 |
| trending | 0.0149 | 0.0229 | 0.0282 | 0.0443 | 0.029 | 0.100 | 0.227 | 6298 | 1.00 | 512 |
| brand_loyalty | 0.0773 | 0.0966 | 0.1056 | 0.1210 | 0.129 | 0.270 | 0.389 | 2200 | 1.00 | 512 |
| **MACRO** | 0.0384 | 0.0514 | 0.0597 | 0.0789 | | | | | | |