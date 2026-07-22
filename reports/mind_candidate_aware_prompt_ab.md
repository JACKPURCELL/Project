# Prompt A/B — user-profile voice vs direct news-content voice

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_divsample_400step/global_step_360/actor/merged_hf`
- 1024 rows (256/intent, natural distribution), greedy, dense retrieval
- OLD = parquet prompt as-is. NEW = requirements block rewritten (no "This user..." voice, explicit multi-target coverage).

## NDCG@10 (all rows)

| intent | OLD | NEW | delta |
|---|---|---|---|
| personalized | 0.4582 | 0.4403 | -0.0179 |
| exploratory | 0.2871 | 0.2798 | -0.0073 |
| trending | 0.5084 | 0.5053 | -0.0031 |
| zeitgeist | 0.4497 | 0.4664 | +0.0166 |
| **MACRO** | 0.4258 | 0.4229 | -0.0029 |

## NDCG@10 (multi-target rows only — the coverage hypothesis)

| intent | n | OLD | NEW | delta |
|---|---|---|---|---|
| personalized | 34 | 0.3443 | 0.3189 | -0.0253 |
| exploratory | 38 | 0.1697 | 0.1749 | +0.0053 |
| trending | 36 | 0.4430 | 0.4219 | -0.0211 |
| zeitgeist | 18 | 0.4316 | 0.4071 | -0.0245 |
| **ALL** | 126 | 0.3323 | 0.3175 | -0.0148 |

## Recall@5 and query length

| intent | R@5 old | R@5 new | qlen old | qlen new | parse-fail old/new |
|---|---|---|---|---|---|
| personalized | 0.5143 | 0.5560 | 81 | 77 | 0/0 |
| exploratory | 0.3493 | 0.3421 | 55 | 49 | 0/0 |
| trending | 0.5973 | 0.5856 | 77 | 60 | 0/0 |
| zeitgeist | 0.5169 | 0.5599 | 70 | 64 | 0/0 |
