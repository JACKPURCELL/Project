# Exploratory window redefinition — learnability check

- Scanned 1500 val-user impressions with history
- `target percentile` = fraction of candidates the Exploratory target beats on
  history-similarity. 0.5 = no signal; >0.5 = target more history-like than a random candidate.
- Goal: a window that lifts percentile above the current ~0.48 while staying 'exploratory'
  (i.e. not collapsing into Personalized's top-3).

| window | rows w/ target | mean target percentile | mean (target-neg) history-sim |
|---|---|---|---|
| current(>top5) | 606 | 0.488 | +0.0054 |
| adj(top3..8) | 397 | 0.564 | +0.0302 |
| adj(top3..10) | 432 | 0.557 | +0.0277 |
| adj(top2..6) | 488 | 0.576 | +0.0333 |

## Reading

- `current(>top5)` should reproduce the ~0.48 near-random percentile from the label diagnostic.
- A good replacement window has percentile clearly > 0.5 (learnable history signal) with a
  healthy row count. `adj(top3..8)` = 'categories the user knows but doesn't favor most'.
