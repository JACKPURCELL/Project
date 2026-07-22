# Session-Exploration definition — pre-retrain validation

- Scanned 2000 held-out val-user impressions (session = last 3 clicks,
  long-term = the rest). top-5 computed on long-term history only.
- Reference populations: original-def Exploratory rows = 862, Personalized rows = 1253

Definition (both need category NOT in long-term top-5 = genuine exploration):
- **cat** variant: target category IS one of the current-session click categories
- **sem** variant: target is among the top-30% session-similar candidates

| variant | rows | targets | overlap w/ Personalized | session percentile | history percentile |
|---|---|---|---|---|---|
| cat | 201 | 218 | 0 | 0.637 | 0.503 |
| sem | 371 | 405 | 0 | 0.818 | 0.695 |

## Reading

- Good outcome: session percentile clearly > 0.5 (learnable from session), history percentile
  near 0.5 (genuinely NOT a long-term interest -> real exploration, not Personalized), overlap
  with Personalized = 0 (disjoint by construction), and enough rows to train/eval.
- If session percentile is also ~0.5, session doesn't predict these clicks either and the intent
  stays unlearnable.
- Compare row count to the original Exploratory row count to see how much data the tighter
  definition retains.
