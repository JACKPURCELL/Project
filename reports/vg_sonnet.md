# Amazon multi-intent — Sonnet zero-shot (us.anthropic.claude-sonnet-4-6)

- 512/intent, full ~25612 catalog

| intent | N@10 | N@50 | N@100 | N@500 | R@100 | R@500 | rank | n |
|---|---|---|---|---|---|---|---|---|
| personalized | 0.0177 | 0.0303 | 0.0369 | 0.0575 | 0.133 | 0.297 | 1932 | 512 |
| complementary | 0.0024 | 0.0066 | 0.0136 | 0.0272 | 0.068 | 0.178 | 2344 | 512 |
| trending | 0.0039 | 0.0092 | 0.0127 | 0.0273 | 0.055 | 0.170 | 3657 | 512 |
| brand_loyalty | 0.0253 | 0.0469 | 0.0523 | 0.0711 | 0.188 | 0.334 | 1486 | 512 |
| **MACRO** | 0.0123 | 0.0233 | 0.0289 | 0.0458 | | | | |

Trained model ref: reports/amazon_multi_intent_step400.md (MACRO N@10 0.039 / N@100 0.060 / N@500 0.079)
