# Exploratory label learnability diagnostic

- 1024 rows (256/intent, natural val)
- History centroid = mean embedding of history+session titles. Signal = is the clicked target
  closer to (or farther from) the user's history than the other candidates?
- `target percentile` = fraction of candidates the target beats on history-similarity.
  0.5 = target is a random pick w.r.t. history (no signal). >0.5 = target more history-like; <0.5 = less.

| intent | cos(target,hist) | cos(neg,hist) | target-neg | target percentile | no-history rows |
|---|---|---|---|---|---|
| personalized | 0.4607 | 0.4117 | +0.0489 | 0.611 | 0 |
| exploratory | 0.4143 | 0.4063 | +0.0080 | 0.484 | 0 |
| trending | 0.4469 | 0.4071 | +0.0398 | 0.562 | 6 |
| zeitgeist | 0.4225 | 0.4205 | +0.0020 | 0.461 | 7 |

## Reading

- **Personalized** is the positive control: targets should be markedly closer to history
  (target-neg > 0, percentile > 0.5).
- **Exploratory**: if percentile ≈ 0.5 and target-neg ≈ 0, the clicked article is, in embedding
  terms, indistinguishable from a random candidate given the history — the label carries no
  learnable history signal and the ceiling is near chance. If percentile is well below 0.5, the
  label is anti-correlated with history (by construction: category NOT in top-5), meaning the
  model must predict *away* from history, which is a much weaker and noisier signal.
