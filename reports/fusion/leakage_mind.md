# Auxiliary-context leakage — mind

Fraction of rows whose target title appears verbatim (first 60 normalized chars) inside the auxiliary block that intent fuses with.
Sample: 150/intent, seed 42.

| intent | aux block(s) | leaked | n | rate |
|---|---|---|---|---|
| personalized | long-term click history+current session | 5 | 150 | 0.033 |
| exploratory | current session | 1 | 150 | 0.007 |
| trending | trending context | 119 | 150 | 0.793  **<- artifact** |
| zeitgeist | zeitgeist context | 0 | 150 | 0.000 |

A high rate does not mean the block is unavailable at inference — it means the
context-only (`alpha=0.0`) column for that intent measures 'the answer is written in
the prompt' rather than 'context makes a good query', so a fusion gain there is not a
retrieval result.

