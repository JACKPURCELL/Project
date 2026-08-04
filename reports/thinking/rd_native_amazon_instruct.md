# Amazon multi-intent test-set eval — native_amazon_instruct

- 256/intent, full ~43982 catalog retrieval, greedy
- Thinking: **off**, max_tokens=384

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | rank | parse | n |
|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.0161 | 0.0323 | 0.0399 | 0.0708 | 0.035 | 0.156 | 0.395 | 1174 | 1.00 | 256 |
| complementary | 0.0053 | 0.0120 | 0.0132 | 0.0240 | 0.008 | 0.047 | 0.133 | 6035 | 1.00 | 256 |
| trending | 0.0041 | 0.0120 | 0.0146 | 0.0271 | 0.008 | 0.059 | 0.156 | 9166 | 1.00 | 256 |
| brand_loyalty | 0.0448 | 0.0591 | 0.0660 | 0.0723 | 0.090 | 0.195 | 0.246 | 5422 | 1.00 | 256 |
| **MACRO** | 0.0176 | 0.0288 | 0.0334 | 0.0486 | | | | | | |