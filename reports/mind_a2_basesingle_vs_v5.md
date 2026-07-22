# A2 ablation: single-query vs multi-intent (same口径, union-of-intent-matched-clicks target)

- 600 impressions, full pool, target = union of intent-matched clicks
- single = 1 query; multi (v5) = 4 intent queries max-pooled
- AUC computed impression-level (pos=union targets, neg=other candidates; 582 impr with both)

| model | AUC | MRR | nDCG@5 | NDCG@10 |
|---|---|---|---|---|
| single-query | 0.5980 | 0.3298 | 0.3174 | 0.3704 |
| multi-intent v5 | 0.6314 | 0.3822 | 0.3625 | 0.4172 |
| **Δ (multi−single)** | +0.0334 | +0.0523 | +0.0451 | +0.0469 |

Interpretation: positive Δ = intent decomposition helps beyond identical context+reward.
Metrics aligned to MIND leaderboard (AUC/MRR/nDCG@5/nDCG@10).
