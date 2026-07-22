# All-intent label separability & achievable ceiling

- 1200 held-out val-user impressions.
- **category distractors** = mean # pool candidates sharing the target's category (lower = more separable).
- **oracle NDCG@10** = ceiling when the query IS the target's own text. If this is < ~0.7 the pool has
  near-duplicate candidates and the label is intrinsically low-ceiling no matter how good the policy is.

| definition | rows | targets | category distractors | ORACLE NDCG@10 (ceiling) |
|---|---|---|---|---|
| pers_cat_top3 | 750 | 1016 | 11.2 | **0.991** |
| pers_subcat_top3 | 413 | 497 | 12.4 | **0.996** |
| pers_entity | 243 | 289 | 13.3 | **0.998** |
| explore_session | 110 | 119 | 6.8 | **0.998** |
| trending | 735 | 898 | 5.7 | **0.997** |
| zeitgeist | 195 | 212 | 8.8 | **0.996** |

## Reading

- If a definition's ORACLE ceiling is high (>0.85) but training NDCG is ~0.3, the label is fine and the
  policy just isn't there yet — keep training / better prompt.
- If the ORACLE ceiling itself is low (~0.4-0.6), the label is intrinsically ambiguous (many near-duplicate
  candidates) — no policy can reach 0.45; the LABEL DEFINITION must change.
- For Personalized, compare cat_top3 vs subcat_top3 vs entity: the one with fewest distractors AND highest
  oracle ceiling is the better label.
