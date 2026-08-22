# Stage 0 — is there anything to distil from Sonnet on MIND?

Same 2048 gold-lane rows for both arms; Sonnet's queries were written from the v7 prompt, so teacher and student saw identical input.

| intent | n | v7 | Sonnet | Δ | Sonnet wins | ties | v7 wins | mean gain on wins | v7 words | Sonnet words |
|---|---|---|---|---|---|---|---|---|---|---|
| personalized | 512 | 0.4063 | 0.4100 | +0.0036 | 147 (29%) | 239 (47%) | 126 (25%) | +0.3179 | 51 | 32 |
| exploratory | 512 | 0.4126 | 0.4663 | +0.0538 | 172 (34%) | 217 (42%) | 123 (24%) | +0.4273 | 59 | 34 |
| trending | 512 | 0.4822 | 0.4904 | +0.0082 | 125 (24%) | 264 (52%) | 123 (24%) | +0.3242 | 57 | 37 |
| zeitgeist | 512 | 0.4507 | 0.4760 | +0.0253 | 129 (25%) | 278 (54%) | 105 (21%) | +0.3629 | 64 | 33 |
| **MACRO** | | **0.4379** | **0.4607** | **+0.0227** | | | | | | |

**Gate PASS** — recomputed Sonnet 0.4607 against published 0.46, v7 0.4379 against 0.438; max drift 0.0007.
