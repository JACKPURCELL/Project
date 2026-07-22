# Amazon multi-intent — Sonnet zero-shot (us.anthropic.claude-sonnet-4-6)

- 512/intent, full ~43982 catalog

| intent | N@10 | N@50 | N@100 | N@500 | R@100 | R@500 | rank | n |
|---|---|---|---|---|---|---|---|---|
| personalized | 0.0325 | 0.0519 | 0.0619 | 0.0904 | 0.215 | 0.438 | 776 | 512 |
| complementary | 0.0198 | 0.0294 | 0.0348 | 0.0478 | 0.104 | 0.207 | 2837 | 512 |
| trending | 0.0083 | 0.0196 | 0.0244 | 0.0377 | 0.102 | 0.207 | 8074 | 512 |
| brand_loyalty | 0.0685 | 0.0932 | 0.1022 | 0.1142 | 0.281 | 0.375 | 2137 | 512 |
| **MACRO** | 0.0323 | 0.0485 | 0.0558 | 0.0725 | | | | |

Trained model ref: reports/amazon_multi_intent_step400.md (MACRO N@10 0.039 / N@100 0.060 / N@500 0.079)
