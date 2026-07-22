# Candidate-Aware Retrieval Sweep — dense vs BM25 vs hybrid

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_divsample_400step/global_step_360/actor/merged_hf`
- Val sample: 1024 rows (256/intent from natural distribution), greedy decode
- BM25 fused in z-normalized space: `score = dense_z + alpha * bm25_z` (alpha=0 → dense only, alpha=1.0 → pure BM25)

## NDCG@10 by intent and fusion weight

| intent | a=0.0 | a=0.2 | a=0.3 | a=0.4 | a=0.5 | a=0.6 | a=0.7 | a=0.8 | a=1.0 | best a | parse-fail |
|---|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.4582 | 0.4548 | 0.4561 | 0.4545 | 0.4544 | 0.4548 | 0.4531 | 0.4541 | 0.4342 | **0.0** | 0/256 |
| exploratory | 0.2874 | 0.2889 | 0.2898 | 0.2904 | 0.2902 | 0.2905 | 0.2917 | 0.2935 | 0.2782 | **0.8** | 0/256 |
| trending | 0.5080 | 0.5028 | 0.5021 | 0.5031 | 0.5020 | 0.5025 | 0.5026 | 0.5013 | 0.4659 | **0.0** | 0/256 |
| zeitgeist | 0.4483 | 0.4548 | 0.4572 | 0.4581 | 0.4580 | 0.4570 | 0.4552 | 0.4558 | 0.4511 | **0.4** | 0/256 |
| **MACRO** | 0.4255 | 0.4253 | 0.4263 | 0.4265 | 0.4261 | 0.4262 | 0.4257 | 0.4262 | 0.4073 | — | — |

## Summary

- Dense-only macro NDCG@10: **0.4255**
- Best uniform alpha=0.4 macro: **0.4265**
- Best **per-intent** hybrid macro: **0.4295**  (gain +0.0040)

Per-intent chosen fusion weights (BM25 weight on top of dense=1):
- personalized: alpha=0.0  (pool median 27)
- exploratory: alpha=0.8  (pool median 27)
- trending: alpha=0.0  (pool median 17)
- zeitgeist: alpha=0.4  (pool median 26)

## Recall@5 at chosen per-intent alpha

- personalized: 0.5143
- exploratory: 0.3376
- trending: 0.5895
- zeitgeist: 0.5456
