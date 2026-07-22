# UNBIASED MIND-aligned eval (all 4 intent queries per impression, no label leak)

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_session_v3_400step/global_step_380/actor/merged_hf`
- Impressions: 2000 (skipped 0)
- Mean clicks/impression: 1.49
- For EVERY impression, all 4 intent queries generated from shared context (no label used to pick queries).
- Query choice is label-independent; max-pool over 4; targets = ALL clicks; pool = full candidates.

| metric | value |
|---|---|
| NDCG@10 | 0.4001 |
| nDCG@5 | 0.3463 |
| MRR | 0.3600 |

## vs biased version & leaderboard
- Biased (label-picked queries) v3: NDCG@10 0.4324, MRR 0.4000
- MIND leaderboard zetik: MRR 0.3780, nDCG@5 0.4175, nDCG@10 0.4735
- Caveat: impression set is still our test subset; split is our seed-42 split, not official dev.
