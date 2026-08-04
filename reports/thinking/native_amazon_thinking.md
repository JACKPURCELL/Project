# Amazon multi-intent test-set eval — Amazon zero-shot (thinking)

- 256/intent, full ~43982 catalog retrieval, greedy
- Thinking: **native**, max_tokens=8192; traces mean 6461 tok (max 8192), truncated 189/1024, kept `<answer>` 934/1024

| intent | N@10 | N@50 | N@100 | N@500 | R@10 | R@100 | R@500 | rank | parse | n |
|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.0099 | 0.0240 | 0.0340 | 0.0624 | 0.023 | 0.152 | 0.371 | 1722 | 0.79 | 256 |
| complementary | 0.0000 | 0.0007 | 0.0027 | 0.0109 | 0.000 | 0.016 | 0.082 | 9937 | 0.88 | 256 |
| trending | 0.0020 | 0.0087 | 0.0119 | 0.0202 | 0.004 | 0.055 | 0.121 | 12326 | 0.92 | 256 |
| brand_loyalty | 0.0095 | 0.0147 | 0.0159 | 0.0229 | 0.012 | 0.043 | 0.098 | 15924 | 0.70 | 256 |
| **MACRO** | 0.0053 | 0.0120 | 0.0161 | 0.0291 | | | | | | |