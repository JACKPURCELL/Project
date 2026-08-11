# MIND text-concat: held-out variant selection

- 1536 rows, `trending` excluded. Variant chosen on one half of each intent, scored on
  the other (2-fold, averaged). `gen only` and `fuse 0.5` are untuned reference points.
- Candidate pool: 21 variants — head-20, head-40, head-80, kw-10, kw-120, kw-15, kw-20, kw-30, kw-40, kw-5, kw-60, kw-80, new-10, new-120, new-15, new-20, new-30, new-40, new-5, new-60, new-80

| intent | gen only | fuse a=0.5 | **concat (held-out)** | picked per fold | vs gen | vs fusion |
|---|---|---|---|---|---|---|
| personalized | 0.4096 | 0.4287 | **0.4189** | kw-5/new-15 | +0.0093 | -0.0098 |
| exploratory | 0.4181 | 0.4273 | **0.4377** | new-80/new-80 | +0.0196 | +0.0104 |
| zeitgeist | 0.4460 | 0.4455 | **0.4562** | kw-40/kw-60 | +0.0102 | +0.0107 |
| **MACRO** | 0.4246 | 0.4338 | **0.4376** | | **+0.0130** | **+0.0038** |

For reference, the in-sample optimum (what the per-intent tables report) and the ceiling:

| intent | in-sample best | its NDCG | held-out | selection cost | per-row oracle alpha |
|---|---|---|---|---|---|
| personalized | kw-15 | 0.4319 | 0.4189 | -0.0130 | 0.5341 |
| exploratory | new-80 | 0.4377 | 0.4377 | +0.0000 | 0.5180 |
| zeitgeist | kw-40 | 0.4580 | 0.4562 | -0.0018 | 0.5036 |
