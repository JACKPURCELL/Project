# MIND: text concatenation vs retrieval-side fusion (trained, fine K sweep checkpoint)

- 1536 rows, `trending` excluded (its aux block contains the target verbatim in 79% of rows)
- Queries are the cached generations; nothing was regenerated and no prompt was changed.
- `head-K` appends the first K words of the history block; `kw-K` the top-K content keywords;
  `new-K` only those keywords **not already present in the generated query**.
- `fuse 0.5` is the vector-space blend at alpha=0.5; `oracle a` is the per-row best alpha (unreachable upper bound).

## 1. NDCG@10 — does putting the history in the text do what alpha does in the scorer?

| variant | personalized | exploratory | zeitgeist | MACRO | vs gen only |
|---|---|---|---|---|---|
| **gen only** | 0.4093 | 0.4180 | 0.4454 | **0.4242** | +0.0000 |
| aux only | 0.3697 | 0.4252 | 0.3575 | 0.3841 | -0.0401 |
| kw-5 | 0.4231 | 0.4198 | 0.4491 | 0.4307 | +0.0065 |
| new-5 | 0.4217 | 0.4266 | 0.4477 | 0.4320 | +0.0078 |
| kw-10 | 0.4247 | 0.4232 | 0.4474 | 0.4318 | +0.0075 |
| new-10 | 0.4249 | 0.4247 | 0.4473 | 0.4323 | +0.0081 |
| kw-15 | 0.4319 | 0.4187 | 0.4530 | 0.4345 | +0.0103 |
| new-15 | 0.4312 | 0.4218 | 0.4526 | 0.4352 | +0.0110 |
| kw-30 | 0.4153 | 0.4234 | 0.4537 | 0.4308 | +0.0066 |
| new-30 | 0.4153 | 0.4297 | 0.4526 | 0.4325 | +0.0083 |
| kw-60 | 0.4131 | 0.4267 | 0.4563 | 0.4321 | +0.0079 |
| new-60 | 0.4132 | 0.4365 | 0.4556 | 0.4351 | +0.0109 |
| kw-120 | 0.4177 | 0.4310 | 0.4563 | 0.4350 | +0.0108 |
| new-120 | 0.4181 | 0.4372 | 0.4556 | 0.4369 | +0.0127 |
| **fuse 0.5** | 0.4288 | 0.4267 | 0.4452 | **0.4336** | +0.0094 |
| oracle a | 0.5337 | 0.5201 | 0.5028 | 0.5189 | +0.0946 |

## 2. Where does the concatenated text land in vector space?

Least-squares projection of `v_concat` onto span{`v_gen`, `v_aux`}, per row, parsed rows only.
`effective alpha` = weight on the generated query. `residual` is the part of `v_concat` that
is in **neither** direction — if concatenation were vector addition it would be 0.

| variant | effective alpha (median) | p10-p90 | residual norm (median) |
|---|---|---|---|
| kw-5 | 0.89 | 0.70 – 0.98 | 0.270 |
| new-5 | 0.85 | 0.66 – 0.97 | 0.314 |
| kw-10 | 0.81 | 0.60 – 0.93 | 0.302 |
| new-10 | 0.77 | 0.58 – 0.92 | 0.331 |
| kw-15 | 0.78 | 0.59 – 0.91 | 0.303 |
| new-15 | 0.75 | 0.57 – 0.90 | 0.317 |
| kw-30 | 0.76 | 0.61 – 0.87 | 0.277 |
| new-30 | 0.76 | 0.59 – 0.88 | 0.291 |
| kw-60 | 0.73 | 0.54 – 0.84 | 0.273 |
| new-60 | 0.74 | 0.57 – 0.86 | 0.286 |
| kw-120 | 0.73 | 0.54 – 0.84 | 0.274 |
| new-120 | 0.74 | 0.57 – 0.86 | 0.286 |

### 2b. Matched comparison: concat vs the vector blend *at concat's own effective alpha*

If concatenation were just a milder blend, it would score whatever the alpha curve scores at
its effective alpha. Anything above that line is the non-linear part doing real work.

| alpha | vector blend MACRO |
|---|---|
| 0.50 | 0.4336 |
| 0.60 | 0.4337 |
| 0.70 | 0.4331 |
| 0.75 | 0.4324 |
| 0.80 | 0.4313 |
| 0.85 | 0.4298 |
| 0.90 | 0.4282 |
| 1.00 | 0.4242 |

## 3. Per-row: is a *different* K per row / per intent the missing piece?

| intent | best fixed variant | its NDCG | per-row oracle over all variants | gap |
|---|---|---|---|---|
| personalized | kw-15 | 0.4319 | 0.5513 | +0.1193 |
| exploratory | new-120 | 0.4372 | 0.5493 | +0.1122 |
| zeitgeist | kw-60 | 0.4563 | 0.5102 | +0.0538 |
| **MACRO** | new-120 | 0.4369 | 0.5369 | |
