# UNBIASED MIND-aligned eval (all 4 intent queries per impression, no label leak)

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- Impressions: 800 (skipped 0)
- Mean clicks/impression: 1.61
- For EVERY impression, all 4 intent queries generated from shared context (no label used to pick queries).
- Query choice is label-independent; max-pool over 4; targets = ALL clicks; pool = full candidates.

| metric | value |
|---|---|
| NDCG@10 | 0.4071 |
| nDCG@5 | 0.3528 |
| MRR | 0.3770 |

## vs biased version & leaderboard
- Biased (label-picked queries) v3: NDCG@10 0.4324, MRR 0.4000
- MIND leaderboard zetik: MRR 0.3780, nDCG@5 0.4175, nDCG@10 0.4735
- Caveat: impression set is still our test subset; split is our seed-42 split, not official dev.
