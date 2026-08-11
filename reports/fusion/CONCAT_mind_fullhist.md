# MIND: text concatenation vs retrieval-side fusion (trained, keywords from FULL history checkpoint)

- 1536 rows, `trending` excluded (its aux block contains the target verbatim in 79% of rows)
- Queries are the cached generations; nothing was regenerated and no prompt was changed.
- `head-K` appends the first K words of the history block; `kw-K` the top-K content keywords;
  `new-K` only those keywords **not already present in the generated query**.
- `fuse 0.5` is the vector-space blend at alpha=0.5; `oracle a` is the per-row best alpha (unreachable upper bound).

## 1. NDCG@10 — does putting the history in the text do what alpha does in the scorer?

| variant | personalized | exploratory | zeitgeist | MACRO | vs gen only |
|---|---|---|---|---|---|
| **gen only** | 0.4094 | 0.4178 | 0.4453 | **0.4242** | +0.0000 |
| aux only | 0.3699 | 0.4265 | 0.3549 | 0.3838 | -0.0404 |
| kw-5 | 0.4499 | 0.4177 | 0.4497 | 0.4391 | +0.0149 |
| new-5 | 0.4505 | 0.4323 | 0.4500 | 0.4443 | +0.0201 |
| shuf-5 | 0.3923 | 0.4045 | 0.4486 | 0.4151 | -0.0090 |
| kw-10 | 0.4577 | 0.4255 | 0.4478 | 0.4437 | +0.0195 |
| new-10 | 0.4526 | 0.4339 | 0.4467 | 0.4444 | +0.0202 |
| shuf-10 | 0.3908 | 0.4103 | 0.4463 | 0.4158 | -0.0084 |
| kw-15 | 0.4499 | 0.4239 | 0.4524 | 0.4421 | +0.0179 |
| new-15 | 0.4481 | 0.4342 | 0.4525 | 0.4449 | +0.0208 |
| shuf-15 | 0.3943 | 0.4104 | 0.4517 | 0.4188 | -0.0054 |
| kw-30 | 0.4419 | 0.4217 | 0.4556 | 0.4397 | +0.0155 |
| new-30 | 0.4401 | 0.4346 | 0.4532 | 0.4426 | +0.0185 |
| shuf-30 | 0.3989 | 0.4040 | 0.4518 | 0.4182 | -0.0059 |
| kw-60 | 0.4362 | 0.4323 | 0.4583 | 0.4423 | +0.0181 |
| new-60 | 0.4340 | 0.4395 | 0.4563 | 0.4433 | +0.0191 |
| shuf-60 | 0.3973 | 0.4007 | 0.4524 | 0.4168 | -0.0074 |
| kw-120 | 0.4316 | 0.4330 | 0.4583 | 0.4409 | +0.0168 |
| new-120 | 0.4287 | 0.4391 | 0.4563 | 0.4414 | +0.0172 |
| shuf-120 | 0.3972 | 0.3987 | 0.4524 | 0.4161 | -0.0081 |
| **fuse 0.5** | 0.4292 | 0.4280 | 0.4459 | **0.4344** | +0.0102 |
| oracle a | 0.5332 | 0.5219 | 0.5019 | 0.5190 | +0.0948 |

## 2. Where does the concatenated text land in vector space?

Least-squares projection of `v_concat` onto span{`v_gen`, `v_aux`}, per row, parsed rows only.
`effective alpha` = weight on the generated query. `residual` is the part of `v_concat` that
is in **neither** direction — if concatenation were vector addition it would be 0.

| variant | effective alpha (median) | p10-p90 | residual norm (median) |
|---|---|---|---|
| kw-5 | 0.93 | 0.75 – 0.99 | 0.263 |
| new-5 | 0.90 | 0.68 – 0.99 | 0.317 |
| shuf-5 | 0.93 | 0.80 – 0.99 | 0.409 |
| kw-10 | 0.86 | 0.69 – 0.94 | 0.305 |
| new-10 | 0.83 | 0.64 – 0.93 | 0.335 |
| shuf-10 | 0.88 | 0.76 – 0.95 | 0.431 |
| kw-15 | 0.83 | 0.66 – 0.92 | 0.303 |
| new-15 | 0.79 | 0.63 – 0.90 | 0.330 |
| shuf-15 | 0.86 | 0.74 – 0.95 | 0.405 |
| kw-30 | 0.77 | 0.61 – 0.88 | 0.293 |
| new-30 | 0.76 | 0.58 – 0.87 | 0.326 |
| shuf-30 | 0.84 | 0.71 – 0.93 | 0.400 |
| kw-60 | 0.75 | 0.55 – 0.86 | 0.283 |
| new-60 | 0.74 | 0.57 – 0.86 | 0.315 |
| shuf-60 | 0.82 | 0.67 – 0.92 | 0.396 |
| kw-120 | 0.74 | 0.54 – 0.86 | 0.279 |
| new-120 | 0.73 | 0.55 – 0.85 | 0.311 |
| shuf-120 | 0.81 | 0.67 – 0.92 | 0.400 |

### 2b. Matched comparison: concat vs the vector blend *at concat's own effective alpha*

If concatenation were just a milder blend, it would score whatever the alpha curve scores at
its effective alpha. Anything above that line is the non-linear part doing real work.

| alpha | vector blend MACRO |
|---|---|
| 0.50 | 0.4344 |
| 0.60 | 0.4337 |
| 0.70 | 0.4327 |
| 0.75 | 0.4323 |
| 0.80 | 0.4321 |
| 0.85 | 0.4306 |
| 0.90 | 0.4282 |
| 1.00 | 0.4242 |

## 3. Per-row: is a *different* K per row / per intent the missing piece?

| intent | best fixed variant | its NDCG | per-row oracle over all variants | gap |
|---|---|---|---|---|
| personalized | kw-10 | 0.4577 | 0.5984 | +0.1407 |
| exploratory | new-60 | 0.4395 | 0.5752 | +0.1357 |
| zeitgeist | kw-60 | 0.4583 | 0.5182 | +0.0599 |
| **MACRO** | new-15 | 0.4449 | 0.5640 | |
