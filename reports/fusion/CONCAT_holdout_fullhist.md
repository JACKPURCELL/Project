# MIND text-concat: held-out variant selection

- 1536 rows, `trending` excluded. Variant chosen on one half of each intent, scored on
  the other (2-fold, averaged). `gen only` and `fuse 0.5` are untuned reference points.
- Candidate pool: 12 variants — kw-10, kw-120, kw-15, kw-30, kw-5, kw-60, new-10, new-120, new-15, new-30, new-5, new-60

| intent | gen only | fuse a=0.5 | **concat (held-out)** | picked per fold | vs gen | vs fusion |
|---|---|---|---|---|---|---|
| personalized | 0.4094 | 0.4292 | **0.4577** | kw-10/kw-10 | +0.0483 | +0.0285 |
| exploratory | 0.4178 | 0.4280 | **0.4327** | new-15/new-60 | +0.0148 | +0.0047 |
| zeitgeist | 0.4453 | 0.4459 | **0.4583** | kw-60/kw-60 | +0.0130 | +0.0124 |
| **MACRO** | 0.4242 | 0.4344 | **0.4495** | | **+0.0254** | **+0.0152** |

For reference, the in-sample optimum (what the per-intent tables report) and the ceiling:

| intent | in-sample best | its NDCG | held-out | selection cost | per-row oracle alpha |
|---|---|---|---|---|---|
| personalized | kw-10 | 0.4577 | 0.4577 | +0.0000 | 0.5332 |
| exploratory | new-60 | 0.4395 | 0.4327 | -0.0069 | 0.5219 |
| zeitgeist | kw-60 | 0.4583 | 0.4583 | -0.0000 | 0.5019 |
