# No-JSON rows dropped — Induced thinking on our trained policies

Dropped from **both** arms: rows where either arm produced no usable JSON query. The same rows are removed on both sides, so the two
means rest on an identical row set and the difference is paired. The earlier `conditional`
column was not paired — it divided each arm by its own parse rate, which discounts whichever
arm failed more and flatters it.

`control (no thinking)` vs `thinking (induced)`.

## MACRO NDCG@10

| Dataset | rows kept | control (no thinking) (all) | thinking (induced) (all) | Δ all | control (no thinking) (kept) | thinking (induced) (kept) | **Δ filtered** |
|---|---|---|---|---|---|---|---|
| **mind** | 1816/2048 | 0.4397 | 0.3877 | -0.0520 | 0.4367 | 0.4360 | **-0.0007** |
| **amazon** | 1893/2048 | 0.0385 | 0.0260 | -0.0125 | 0.0396 | 0.0281 | **-0.0114** |
| **esci** | 1070/1200 | 0.2640 | 0.2197 | -0.0443 | 0.2666 | 0.2607 | **-0.0059** |

*all* = every row, failures scored 0 (the protocol number). *kept* = rows that
succeeded in both arms. `rows kept` is the honest denominator: where it collapses, the Δ
next to it is a survivor-biased sample of the easy rows, not a measurement.


### mind

| intent | rows kept | failed (A/B) | A all | B all | Δ all | A kept | B kept | Δ filtered |
|---|---|---|---|---|---|---|---|---|
| personalized | 421/512 | 1/90 | 0.4113 | 0.3182 | -0.0931 | 0.3920 | 0.3869 | -0.0050 |
| exploratory | 472/512 | 0/40 | 0.4123 | 0.3948 | -0.0175 | 0.4160 | 0.4283 | +0.0123 |
| trending | 470/512 | 0/42 | 0.4869 | 0.4359 | -0.0510 | 0.4871 | 0.4749 | -0.0122 |
| zeitgeist | 453/512 | 3/58 | 0.4483 | 0.4017 | -0.0465 | 0.4518 | 0.4540 | +0.0022 |

### amazon

| intent | rows kept | failed (A/B) | A all | B all | Δ all | A kept | B kept | Δ filtered |
|---|---|---|---|---|---|---|---|---|
| personalized | 507/512 | 0/5 | 0.0312 | 0.0349 | +0.0037 | 0.0315 | 0.0352 | +0.0037 |
| complementary | 483/512 | 0/29 | 0.0303 | 0.0103 | -0.0200 | 0.0313 | 0.0109 | -0.0203 |
| trending | 447/512 | 0/65 | 0.0146 | 0.0110 | -0.0036 | 0.0145 | 0.0126 | -0.0018 |
| brand_loyalty | 456/512 | 0/56 | 0.0780 | 0.0479 | -0.0301 | 0.0811 | 0.0538 | -0.0273 |

### esci

| intent | rows kept | failed (A/B) | A all | B all | Δ all | A kept | B kept | Δ filtered |
|---|---|---|---|---|---|---|---|---|
| exact | 315/400 | 1/85 | 0.5290 | 0.4064 | -0.1226 | 0.5336 | 0.5161 | -0.0175 |
| substitute | 392/400 | 0/8 | 0.1447 | 0.1333 | -0.0114 | 0.1430 | 0.1360 | -0.0069 |
| complement | 363/400 | 1/36 | 0.1182 | 0.1194 | +0.0011 | 0.1234 | 0.1301 | +0.0068 |
