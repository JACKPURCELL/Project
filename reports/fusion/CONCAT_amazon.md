# Amazon Beauty: appending purchase-history keywords to the generated query

- 1024 rows, 256/intent, trained checkpoint, cached generations.
- Full 44k-item catalogue, one target per row. NDCG@10 is zero on most rows whatever the
  query, so recall@100 and the median rank carry the signal.
- `head-K` = leading K words of the history (not keywords); `shuf-K` = another user's
  keywords. On MIND these came out ~0 and negative, which is what rules out
  'any extra text helps' and 'length helps'.

## NDCG@10

| variant | personalized | complementary | trending | brand_loyalty | MACRO |
|---|---|---|---|---|---|
| gen only | 0.0291 | 0.0438 | 0.0103 | 0.0600 | 0.0358 |
| kw-10 | 0.0267 | 0.0379 | 0.0113 | 0.0529 | 0.0322  (-0.0036) |
| head-10 | 0.0279 | 0.0442 | 0.0103 | 0.0541 | 0.0341  (-0.0017) |
| shuf-10 | 0.0218 | 0.0344 | 0.0120 | 0.0451 | 0.0283  (-0.0075) |
| kw-20 | 0.0318 | 0.0323 | 0.0111 | 0.0606 | 0.0340  (-0.0018) |
| head-20 | 0.0178 | 0.0303 | 0.0113 | 0.0510 | 0.0276  (-0.0082) |
| shuf-20 | 0.0190 | 0.0269 | 0.0113 | 0.0487 | 0.0265  (-0.0093) |
| kw-40 | 0.0331 | 0.0381 | 0.0115 | 0.0562 | 0.0347  (-0.0010) |
| head-40 | 0.0327 | 0.0288 | 0.0115 | 0.0538 | 0.0317  (-0.0041) |
| shuf-40 | 0.0216 | 0.0303 | 0.0115 | 0.0524 | 0.0290  (-0.0068) |

## recall@100

| variant | personalized | complementary | trending | brand_loyalty | MACRO |
|---|---|---|---|---|---|
| gen only | 0.1719 | 0.1992 | 0.1133 | 0.2734 | 0.1895 |
| kw-10 | 0.1836 | 0.1875 | 0.1094 | 0.2578 | 0.1846  (-0.0049) |
| head-10 | 0.1719 | 0.2031 | 0.1094 | 0.2617 | 0.1865  (-0.0029) |
| shuf-10 | 0.1367 | 0.1680 | 0.1094 | 0.2109 | 0.1562  (-0.0332) |
| kw-20 | 0.1680 | 0.1562 | 0.0977 | 0.2812 | 0.1758  (-0.0137) |
| head-20 | 0.1797 | 0.1562 | 0.1016 | 0.2656 | 0.1758  (-0.0137) |
| shuf-20 | 0.1406 | 0.1367 | 0.0977 | 0.2188 | 0.1484  (-0.0410) |
| kw-40 | 0.1641 | 0.1836 | 0.1055 | 0.2578 | 0.1777  (-0.0117) |
| head-40 | 0.1875 | 0.1797 | 0.1094 | 0.2734 | 0.1875  (-0.0020) |
| shuf-40 | 0.1406 | 0.1602 | 0.0977 | 0.2266 | 0.1562  (-0.0332) |

## median rank

| variant | personalized | complementary | trending | brand_loyalty | MACRO |
|---|---|---|---|---|---|
| gen only | 1,222 | 1,776 | 4,869 | 2,500 | 2,592 |
| kw-10 | 913 | 1,672 | 5,536 | 1,152 | 2,318 |
| head-10 | 1,184 | 1,950 | 5,126 | 2,811 | 2,768 |
| shuf-10 | 2,396 | 2,850 | 5,230 | 2,976 | 3,363 |
| kw-20 | 756 | 1,716 | 4,411 | 1,144 | 2,007 |
| head-20 | 780 | 2,069 | 4,854 | 1,250 | 2,238 |
| shuf-20 | 2,581 | 3,128 | 4,930 | 2,731 | 3,342 |
| kw-40 | 830 | 1,837 | 4,692 | 1,264 | 2,156 |
| head-40 | 835 | 1,837 | 4,862 | 1,576 | 2,278 |
| shuf-40 | 2,328 | 2,930 | 4,860 | 3,023 | 3,285 |

