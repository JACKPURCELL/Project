# Amazon multi-intent — Sonnet zero-shot (us.anthropic.claude-sonnet-4-6)

- 512/intent, full ~15130 catalog

| intent | N@10 | N@50 | N@100 | N@500 | R@100 | R@500 | rank | n |
|---|---|---|---|---|---|---|---|---|
| personalized | 0.1511 | 0.1689 | 0.1791 | 0.2033 | 0.361 | 0.551 | 345 | 512 |
| complementary | 0.3120 | 0.3426 | 0.3495 | 0.3626 | 0.588 | 0.688 | 28 | 512 |
| trending | 0.0731 | 0.0874 | 0.0924 | 0.1085 | 0.197 | 0.326 | 1378 | 512 |
| brand_loyalty | 0.3092 | 0.3261 | 0.3304 | 0.3405 | 0.498 | 0.578 | 121 | 512 |
| **MACRO** | 0.2114 | 0.2312 | 0.2379 | 0.2537 | | | | |

Trained model ref: reports/amazon_multi_intent_step400.md (MACRO N@10 0.039 / N@100 0.060 / N@500 0.079)
