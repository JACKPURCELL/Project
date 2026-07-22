# Personalized session-disambiguation A/B

- Checkpoint: `checkpoints/mind_candidate_aware_intent_next1_session_v2_400step/global_step_380/actor/merged_hf`
- 512 personalized val rows, greedy, dense retrieval
- OLD = current prompt. NEW = objective adds 'pick the recurring interest the current session is on'.

| variant | NDCG@10 | Recall@5 |
|---|---|---|
| OLD | 0.3130 | 0.3782 |
| NEW (session-disambig) | 0.3300 | 0.3985 |
| delta | +0.0170 | +0.0203 |
