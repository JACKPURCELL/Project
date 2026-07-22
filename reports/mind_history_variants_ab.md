# History-variant A/B (v3 checkpoint, greedy, dense) — Personalized & Exploratory

- 512 rows (256/intent). Only the LONG-TERM history block changes; session identical.
- hist15 = current cap; hist50 = 50 items; profile = Sonnet ~300-tok user profile replacing history.

| intent | hist15 | hist50 | profile |
|---|---|---|---|
| personalized | 0.3958 | 0.3953 | 0.4109 |
| exploratory | 0.3251 | 0.3328 | 0.2990 |
| **avg** | 0.3605 | 0.3640 | 0.3549 |

Reference (same protocol, current model): Personalized 0.369, Exploratory 0.377; Sonnet zero-shot Exploratory 0.459.
