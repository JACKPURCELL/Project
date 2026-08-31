# Amazon multi-intent — Sonnet zero-shot (us.anthropic.claude-sonnet-4-6)

- 512/intent, full ~43982 catalog

| intent | N@10 | N@50 | N@100 | N@500 | R@100 | R@500 | rank | n |
|---|---|---|---|---|---|---|---|---|
| personalized | 0.0450 | 0.0699 | 0.0794 | 0.1037 | 0.273 | 0.457 | 658 | 512 |
| complementary | 0.0167 | 0.0278 | 0.0307 | 0.0452 | 0.100 | 0.217 | 2817 | 512 |
| trending | 0.0130 | 0.0212 | 0.0272 | 0.0418 | 0.105 | 0.219 | 7866 | 512 |
| brand_loyalty | 0.0582 | 0.0819 | 0.0905 | 0.1104 | 0.268 | 0.424 | 994 | 512 |
| **MACRO** | 0.0332 | 0.0502 | 0.0569 | 0.0753 | | | | |

Trained model ref: reports/amazon_multi_intent_step400.md (MACRO N@10 0.039 / N@100 0.060 / N@500 0.079)
