# Personalized history-summary A/B (Sonnet zero-shot, candidate-pool NDCG@10)

- 400 personalized rows. Reference: our v6 Personalized = 0.377

| variant | NDCG@10 |
|---|---|
| A_current | 0.4058 |
| B_catpct | 0.4145 |
| C_detail | 0.4110 |

A_current=raw history list; B_catpct=+category-% summary; C_detail=+within-category subtypes/entities.
