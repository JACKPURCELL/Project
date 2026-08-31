# Amazon multi-intent — Sonnet zero-shot (us.anthropic.claude-sonnet-4-6)

- 512/intent, full ~43982 catalog

| intent | N@10 | N@50 | N@100 | N@500 | R@100 | R@500 | rank | n |
|---|---|---|---|---|---|---|---|---|
| personalized | 0.0244 | 0.0446 | 0.0534 | 0.0693 | 0.201 | 0.324 | 2334 | 512 |
| complementary | 0.0078 | 0.0116 | 0.0151 | 0.0296 | 0.053 | 0.166 | 3799 | 512 |
| trending | 0.0026 | 0.0070 | 0.0124 | 0.0235 | 0.059 | 0.146 | 6315 | 512 |
| brand_loyalty | 0.0468 | 0.0646 | 0.0726 | 0.0902 | 0.211 | 0.348 | 2800 | 512 |
| **MACRO** | 0.0204 | 0.0320 | 0.0384 | 0.0531 | | | | |

Trained model ref: reports/amazon_multi_intent_step400.md (MACRO N@10 0.039 / N@100 0.060 / N@500 0.079)
