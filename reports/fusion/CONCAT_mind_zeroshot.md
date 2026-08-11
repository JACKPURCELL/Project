# MIND: text concatenation vs retrieval-side fusion (zero-shot base checkpoint)

- 1536 rows, `trending` excluded (its aux block contains the target verbatim in 79% of rows)
- Queries are the cached generations; nothing was regenerated and no prompt was changed.
- `head-K` appends the first K words of the history block; `kw-K` the top-K content keywords;
  `new-K` only those keywords **not already present in the generated query**.
- `fuse 0.5` is the vector-space blend at alpha=0.5; `oracle a` is the per-row best alpha (unreachable upper bound).

## 1. NDCG@10 — does putting the history in the text do what alpha does in the scorer?

| variant | personalized | exploratory | zeitgeist | MACRO | vs gen only |
|---|---|---|---|---|---|
| **gen only** | 0.4216 | 0.3491 | 0.3879 | **0.3862** | +0.0000 |
| aux only | 0.3693 | 0.4239 | 0.3575 | 0.3836 | -0.0026 |
| kw-15 | 0.4382 | 0.3789 | 0.3991 | 0.4054 | +0.0192 |
| new-15 | 0.4371 | 0.3786 | 0.4016 | 0.4057 | +0.0195 |
| shuf-15 | 0.4102 | 0.3495 | 0.3934 | 0.3844 | -0.0018 |
| kw-60 | 0.4291 | 0.3798 | 0.3988 | 0.4026 | +0.0164 |
| new-60 | 0.4294 | 0.3826 | 0.4018 | 0.4046 | +0.0184 |
| shuf-60 | 0.4119 | 0.3520 | 0.4003 | 0.3881 | +0.0019 |
| kw-120 | 0.4332 | 0.3797 | 0.3988 | 0.4039 | +0.0177 |
| new-120 | 0.4305 | 0.3826 | 0.4018 | 0.4050 | +0.0188 |
| shuf-120 | 0.4169 | 0.3512 | 0.4003 | 0.3894 | +0.0032 |
| **fuse 0.5** | 0.4399 | 0.3851 | 0.3892 | **0.4047** | +0.0185 |
| oracle a | 0.5417 | 0.5022 | 0.4508 | 0.4982 | +0.1120 |

## 2. Where does the concatenated text land in vector space?

Least-squares projection of `v_concat` onto span{`v_gen`, `v_aux`}, per row, parsed rows only.
`effective alpha` = weight on the generated query. `residual` is the part of `v_concat` that
is in **neither** direction — if concatenation were vector addition it would be 0.

| variant | effective alpha (median) | p10-p90 | residual norm (median) |
|---|---|---|---|
| kw-15 | 0.75 | 0.56 – 0.89 | 0.347 |
| new-15 | 0.73 | 0.55 – 0.88 | 0.348 |
| shuf-15 | 0.85 | 0.72 – 0.93 | 0.437 |
| kw-60 | 0.70 | 0.54 – 0.84 | 0.288 |
| new-60 | 0.70 | 0.55 – 0.84 | 0.295 |
| shuf-60 | 0.81 | 0.67 – 0.91 | 0.399 |
| kw-120 | 0.70 | 0.53 – 0.84 | 0.287 |
| new-120 | 0.71 | 0.54 – 0.84 | 0.295 |
| shuf-120 | 0.81 | 0.67 – 0.91 | 0.399 |

### 2b. Matched comparison: concat vs the vector blend *at concat's own effective alpha*

If concatenation were just a milder blend, it would score whatever the alpha curve scores at
its effective alpha. Anything above that line is the non-linear part doing real work.

| alpha | vector blend MACRO |
|---|---|
| 0.50 | 0.4047 |
| 0.60 | 0.4021 |
| 0.70 | 0.3977 |
| 0.75 | 0.3962 |
| 0.80 | 0.3940 |
| 0.85 | 0.3918 |
| 0.90 | 0.3893 |
| 1.00 | 0.3862 |

## 3. Per-row: is a *different* K per row / per intent the missing piece?

| intent | best fixed variant | its NDCG | per-row oracle over all variants | gap |
|---|---|---|---|---|
| personalized | kw-15 | 0.4382 | 0.5549 | +0.1167 |
| exploratory | aux only | 0.4239 | 0.5220 | +0.0981 |
| zeitgeist | new-60 | 0.4018 | 0.4701 | +0.0683 |
| **MACRO** | new-15 | 0.4057 | 0.5157 | |
