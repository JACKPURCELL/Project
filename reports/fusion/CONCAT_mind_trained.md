# MIND: text concatenation vs retrieval-side fusion (trained checkpoint)

- 1536 rows, `trending` excluded (its aux block contains the target verbatim in 79% of rows)
- Queries are the cached generations; nothing was regenerated and no prompt was changed.
- `head-K` appends the first K words of the history block; `kw-K` the top-K content keywords;
  `new-K` only those keywords **not already present in the generated query**.
- `fuse 0.5` is the vector-space blend at alpha=0.5; `oracle a` is the per-row best alpha (unreachable upper bound).

## 1. NDCG@10 — does putting the history in the text do what alpha does in the scorer?

| variant | personalized | exploratory | zeitgeist | MACRO | vs gen only |
|---|---|---|---|---|---|
| **gen only** | 0.4096 | 0.4181 | 0.4460 | **0.4246** | +0.0000 |
| aux only | 0.3695 | 0.4226 | 0.3564 | 0.3828 | -0.0418 |
| head-20 | 0.4085 | 0.4104 | 0.4471 | 0.4220 | -0.0026 |
| kw-20 | 0.4270 | 0.4229 | 0.4520 | 0.4340 | +0.0094 |
| new-20 | 0.4231 | 0.4305 | 0.4506 | 0.4347 | +0.0101 |
| shuf-20 | 0.4046 | 0.4068 | 0.4558 | 0.4224 | -0.0022 |
| head-40 | 0.4100 | 0.4158 | 0.4480 | 0.4246 | +0.0000 |
| kw-40 | 0.4155 | 0.4237 | 0.4580 | 0.4324 | +0.0079 |
| new-40 | 0.4132 | 0.4320 | 0.4561 | 0.4337 | +0.0092 |
| shuf-40 | 0.4015 | 0.3994 | 0.4541 | 0.4183 | -0.0062 |
| head-80 | 0.4109 | 0.4121 | 0.4446 | 0.4226 | -0.0020 |
| kw-80 | 0.4169 | 0.4315 | 0.4566 | 0.4350 | +0.0104 |
| new-80 | 0.4191 | 0.4377 | 0.4557 | 0.4375 | +0.0129 |
| shuf-80 | 0.4002 | 0.3985 | 0.4532 | 0.4173 | -0.0072 |
| **fuse 0.5** | 0.4287 | 0.4273 | 0.4455 | **0.4338** | +0.0092 |
| oracle a | 0.5341 | 0.5180 | 0.5036 | 0.5186 | +0.0940 |

## 2. Where does the concatenated text land in vector space?

Least-squares projection of `v_concat` onto span{`v_gen`, `v_aux`}, per row, parsed rows only.
`effective alpha` = weight on the generated query. `residual` is the part of `v_concat` that
is in **neither** direction — if concatenation were vector addition it would be 0.

| variant | effective alpha (median) | p10-p90 | residual norm (median) |
|---|---|---|---|
| head-20 | 0.85 | 0.69 – 0.94 | 0.240 |
| kw-20 | 0.78 | 0.61 – 0.89 | 0.283 |
| new-20 | 0.77 | 0.58 – 0.90 | 0.298 |
| shuf-20 | 0.86 | 0.72 – 0.94 | 0.369 |
| head-40 | 0.79 | 0.64 – 0.89 | 0.252 |
| kw-40 | 0.74 | 0.58 – 0.85 | 0.275 |
| new-40 | 0.74 | 0.57 – 0.87 | 0.289 |
| shuf-40 | 0.84 | 0.68 – 0.92 | 0.373 |
| head-80 | 0.72 | 0.51 – 0.87 | 0.261 |
| kw-80 | 0.72 | 0.54 – 0.84 | 0.274 |
| new-80 | 0.74 | 0.57 – 0.86 | 0.285 |
| shuf-80 | 0.82 | 0.66 – 0.92 | 0.374 |

### 2b. Matched comparison: concat vs the vector blend *at concat's own effective alpha*

If concatenation were just a milder blend, it would score whatever the alpha curve scores at
its effective alpha. Anything above that line is the non-linear part doing real work.

| alpha | vector blend MACRO |
|---|---|
| 0.50 | 0.4338 |
| 0.60 | 0.4339 |
| 0.70 | 0.4332 |
| 0.75 | 0.4317 |
| 0.80 | 0.4322 |
| 0.85 | 0.4302 |
| 0.90 | 0.4289 |
| 1.00 | 0.4246 |

## 3. Per-row: is a *different* K per row / per intent the missing piece?

| intent | best fixed variant | its NDCG | per-row oracle over all variants | gap |
|---|---|---|---|---|
| personalized | kw-20 | 0.4270 | 0.5451 | +0.1181 |
| exploratory | new-80 | 0.4377 | 0.5489 | +0.1111 |
| zeitgeist | kw-40 | 0.4580 | 0.5138 | +0.0558 |
| **MACRO** | new-80 | 0.4375 | 0.5360 | |
