# MIND-aligned evaluation (max-pool over intent queries, all clicks as targets)

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_session_v3_400step/global_step_380/actor/merged_hf`
- Impressions evaluated: 3000 (skipped 0)
- Mean clicks/impression (targets): 1.51
- Pool = full impression candidates (verified identical to raw MIND).
- Target = ALL original clicks (not intent-split, unlabeled clicks kept).
- Query = max-pool over the impression's available intent queries (1-4).

| metric | value |
|---|---|
| NDCG@10 | 0.4324 |
| nDCG@5 | 0.3783 |
| MRR | 0.4000 |

## Caveat
- Impression set is still the subset where >=1 click matched an intent rule (not the full
  MIND impression set), and the model is intent-conditioned. This measures the cost of the
  intent-split under a MIND-style ranking, NOT a leaderboard-postable number.
- MIND leaderboard reference (zetik): AUC 0.7326, MRR 0.3780, nDCG@5 0.4175, nDCG@10 0.4735.
