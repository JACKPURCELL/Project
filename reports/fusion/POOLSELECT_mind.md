# MIND: naming candidates from the impression pool instead of describing content

- 1536 rows, `trending` excluded. Trained checkpoint, cached generations.
- Candidates are selected by a rule that never sees the label: `self` ranks the pool with the
  generated query, `hist` ranks it with the long-term-history vector. `oracle` is the target's
  own title and is a **ceiling, not a method** — it is what perfect selection would score.

| variant | personalized | exploratory | zeitgeist | MACRO | vs gen only |
|---|---|---|---|---|---|
| gen only | 0.4099 | 0.4174 | 0.4446 | 0.4240 | +0.0000 |
| kw-15 | 0.4307 | 0.4177 | 0.4529 | 0.4338 | +0.0098 |
| gen + cand-self-1 | 0.4057 | 0.4106 | 0.4503 | 0.4222 | -0.0018 |
| cand-self-1 alone | 0.3954 | 0.3911 | 0.4379 | 0.4082 | -0.0158 |
| gen + cand-hist-1 | 0.4124 | 0.4100 | 0.4390 | 0.4205 | -0.0035 |
| cand-hist-1 alone | 0.3565 | 0.3738 | 0.3470 | 0.3591 | -0.0648 |
| gen + cand-self-3 | 0.4087 | 0.4142 | 0.4527 | 0.4252 | +0.0012 |
| cand-self-3 alone | 0.3973 | 0.3973 | 0.4423 | 0.4123 | -0.0117 |
| gen + cand-hist-3 | 0.4151 | 0.4258 | 0.4452 | 0.4287 | +0.0048 |
| cand-hist-3 alone | 0.3586 | 0.4013 | 0.3743 | 0.3781 | -0.0459 |
| gen + cand-oracle-1 | 0.8858 | 0.9349 | 0.8949 | 0.9052 | +0.4812 |
| cand-oracle-1 alone | 0.9315 | 0.9750 | 0.9834 | 0.9633 | +0.5394 |
