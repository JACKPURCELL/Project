# Truncation removed — Induced thinking on our trained policies

Truncated rows are dropped from **both** arms, using the union of rows truncated in either,
so the two arms are averaged over an identical row set. This is a paired comparison; the
earlier `conditional` column was not, and flattered whichever arm truncated more.

`control (no thinking)` vs `thinking (induced)`.

## MACRO NDCG@10

| Dataset | rows kept | control (no thinking) (all) | thinking (induced) (all) | Δ all | control (no thinking) (kept) | thinking (induced) (kept) | **Δ no-truncation** |
|---|---|---|---|---|---|---|---|
| **mind** | 1890/2048 | 0.4397 | 0.3877 | -0.0520 | 0.4372 | 0.4187 | **-0.0185** |
| **amazon** | 2001/2048 | 0.0385 | 0.0260 | -0.0125 | 0.0394 | 0.0270 | **-0.0124** |
| **esci** | 1192/1200 | 0.2640 | 0.2197 | -0.0443 | 0.2635 | 0.2196 | **-0.0439** |

*all* = every row, unparsed scored 0 (the protocol number). *kept* = rows truncated in
neither arm. `rows kept` is the honest denominator: read a Δ only where it is large.


### mind

| intent | rows kept | truncated (A/B) | A all | B all | Δ all | A kept | B kept | Δ no-truncation |
|---|---|---|---|---|---|---|---|---|
| personalized | 429/512 | 1/82 | 0.4113 | 0.3182 | -0.0931 | 0.3940 | 0.3797 | -0.0143 |
| exploratory | 489/512 | 0/23 | 0.4123 | 0.3948 | -0.0175 | 0.4152 | 0.4134 | -0.0018 |
| trending | 508/512 | 0/4 | 0.4869 | 0.4359 | -0.0510 | 0.4862 | 0.4394 | -0.0469 |
| zeitgeist | 464/512 | 1/48 | 0.4483 | 0.4017 | -0.0465 | 0.4534 | 0.4424 | -0.0111 |

### amazon

| intent | rows kept | truncated (A/B) | A all | B all | Δ all | A kept | B kept | Δ no-truncation |
|---|---|---|---|---|---|---|---|---|
| personalized | 508/512 | 0/4 | 0.0312 | 0.0349 | +0.0037 | 0.0314 | 0.0351 | +0.0037 |
| complementary | 504/512 | 0/8 | 0.0303 | 0.0103 | -0.0200 | 0.0308 | 0.0105 | -0.0203 |
| trending | 510/512 | 0/2 | 0.0146 | 0.0110 | -0.0036 | 0.0147 | 0.0111 | -0.0036 |
| brand_loyalty | 479/512 | 0/33 | 0.0780 | 0.0479 | -0.0301 | 0.0808 | 0.0512 | -0.0296 |

### esci

| intent | rows kept | truncated (A/B) | A all | B all | Δ all | A kept | B kept | Δ no-truncation |
|---|---|---|---|---|---|---|---|---|
| exact | 398/400 | 0/2 | 0.5290 | 0.4064 | -0.1226 | 0.5306 | 0.4075 | -0.1231 |
| substitute | 396/400 | 0/4 | 0.1447 | 0.1333 | -0.0114 | 0.1411 | 0.1327 | -0.0085 |
| complement | 398/400 | 1/1 | 0.1182 | 0.1194 | +0.0011 | 0.1188 | 0.1187 | -0.0001 |
