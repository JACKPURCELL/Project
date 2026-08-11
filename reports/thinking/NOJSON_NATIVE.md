# No-JSON rows dropped — Native thinker vs instruct, zero-shot

Dropped from **both** arms: rows where either arm produced no usable JSON query. The same rows are removed on both sides, so the two
means rest on an identical row set and the difference is paired. The earlier `conditional`
column was not paired — it divided each arm by its own parse rate, which discounts whichever
arm failed more and flatters it.

`instruct (no thinking)` vs `thinking (native)`.

## MACRO NDCG@10

| Dataset | rows kept | instruct (no thinking) (all) | thinking (native) (all) | Δ all | instruct (no thinking) (kept) | thinking (native) (kept) | **Δ filtered** |
|---|---|---|---|---|---|---|---|
| **mind** | 192/1024 | 0.3934 | 0.0981 | -0.2953 | 0.4598 | 0.4908 | **+0.0309** |
| **amazon** | 843/1024 | 0.0176 | 0.0053 | -0.0123 | 0.0186 | 0.0070 | **-0.0116** |
| **esci** | 556/600 | 0.2003 | 0.2116 | +0.0114 | 0.2035 | 0.2408 | **+0.0372** |

*all* = every row, failures scored 0 (the protocol number). *kept* = rows that
succeeded in both arms. `rows kept` is the honest denominator: where it collapses, the Δ
next to it is a survivor-biased sample of the easy rows, not a measurement.


### mind

| intent | rows kept | failed (A/B) | A all | B all | Δ all | A kept | B kept | Δ filtered |
|---|---|---|---|---|---|---|---|---|
| personalized | 7/256 | 1/249 | 0.3867 | 0.0120 | -0.3748 | 0.4277 | 0.4376 | +0.0099 |
| exploratory | 88/256 | 1/168 | 0.3573 | 0.1794 | -0.1779 | 0.4310 | 0.5218 | +0.0909 |
| trending | 44/256 | 5/211 | 0.4623 | 0.0971 | -0.3652 | 0.5342 | 0.5507 | +0.0165 |
| zeitgeist | 53/256 | 18/199 | 0.3672 | 0.1040 | -0.2632 | 0.4465 | 0.4530 | +0.0065 |

### amazon

| intent | rows kept | failed (A/B) | A all | B all | Δ all | A kept | B kept | Δ filtered |
|---|---|---|---|---|---|---|---|---|
| personalized | 203/256 | 0/53 | 0.0161 | 0.0099 | -0.0062 | 0.0163 | 0.0125 | -0.0039 |
| complementary | 225/256 | 1/30 | 0.0053 | 0.0000 | -0.0053 | 0.0060 | 0.0000 | -0.0060 |
| trending | 235/256 | 1/20 | 0.0041 | 0.0020 | -0.0022 | 0.0045 | 0.0021 | -0.0024 |
| brand_loyalty | 180/256 | 0/76 | 0.0448 | 0.0095 | -0.0353 | 0.0477 | 0.0135 | -0.0342 |

### esci

| intent | rows kept | failed (A/B) | A all | B all | Δ all | A kept | B kept | Δ filtered |
|---|---|---|---|---|---|---|---|---|
| exact | 161/200 | 3/36 | 0.3614 | 0.3890 | +0.0277 | 0.3709 | 0.4752 | +0.1044 |
| substitute | 197/200 | 0/3 | 0.1226 | 0.1243 | +0.0017 | 0.1217 | 0.1262 | +0.0045 |
| complement | 198/200 | 1/1 | 0.1168 | 0.1216 | +0.0048 | 0.1180 | 0.1209 | +0.0029 |
