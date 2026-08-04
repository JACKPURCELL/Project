# A2 ablation: single-query vs multi-intent (same口径, union-of-intent-matched-clicks target)

- 600 impressions, full pool, target = union of intent-matched clicks
- single = 1 query; multi (v7-trained) = 4 intent queries max-pooled
- single ckpt: `checkpoints/mind_single_query_multi_400step/global_step_400/actor/merged_hf`
- multi ckpt: `checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf`
- AUC computed impression-level (pos=union targets, neg=other candidates; 600 impr with both)

| model | AUC | MRR | nDCG@5 | NDCG@10 |
|---|---|---|---|---|
| single-query | 0.5991 | 0.3437 | 0.3340 | 0.3884 |
| multi-intent v7-trained | 0.6357 | 0.3851 | 0.3700 | 0.4224 |
| **Δ (multi−single)** | +0.0366 | +0.0414 | +0.0360 | +0.0340 |

Interpretation: positive Δ = intent decomposition helps beyond identical context+reward.
Metrics aligned to MIND leaderboard (AUC/MRR/nDCG@5/nDCG@10).
