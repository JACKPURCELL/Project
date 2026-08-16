# B/G controls — path count vs intent information: esci (NDCG@100)

All rows use A1's label-free protocol on identical rows, fusion `zmax`. 1200 rows, paired bootstrap 10,000 resamples against INTENT-Q. Metric: **NDCG@100**.

| control | paths | intent info | trained | NDCG@100 (MACRO) | Δ vs INTENT-Q [95% CI] | p |
|---|---|---|---|---|---|---|
| no-generation floor | 1 | — | — | 0.6296 | +0.0131 [+0.0092, +0.0170] | 0.000 |
| base single-query | 1 | in prompt | no | 0.4977 | -0.1188 [-0.1323, -0.1053] | 0.000 |
| trained single-query | 1 | in prompt | yes | 0.5847 | -0.0318 [-0.0399, -0.0240] | 0.000 |
| B2 temperature multi-path | m | none | yes (single-query policy) | 0.6012 (range 0.6010–0.6013, 3 seeds) | -0.0153 [-0.0219, -0.0090] | 0.000 |
| G4 unlabelled decomposition | m | none | no | 0.5148 | -0.1017 [-0.1118, -0.0920] | 0.000 |
| B3 instruction variants | m | retriever instruction | no | 0.5670 | -0.0494 [-0.0578, -0.0414] | 0.000 |
| base per-intent | m | yes | no | 0.4773 | -0.1392 [-0.1497, -0.1289] | 0.000 |
| INTENT-Q | m | yes | yes | 0.6165 | — | — |

## The isolations

Each pair varies exactly one factor and holds the training state fixed, so none of them is confounded by "one arm was trained and the other was not".

- **m paths, **zero** intent information (same trained single-query policy, sampled m times, seed-averaged)**: 0.6012 vs 0.5847 = **+0.0165** [+0.0122, +0.0211], p=0.000
- **m paths **with** the explicit intent set (both zero-shot)**: 0.4773 vs 0.4977 = **-0.0204** [-0.0312, -0.0089], p=0.000
- **the explicit intent set vs an unlabelled decomposition (both zero-shot, both m paths)**: 0.4773 vs 0.5148 = **-0.0375** [-0.0484, -0.0267], p=0.000
- **decomposition after training (both trained, both intent-set-aware)**: 0.6165 vs 0.5847 = **+0.0318** [+0.0240, +0.0399], p=0.000

> B2 and G4 are **not** comparable to each other: B2 samples m times from the *trained* single-query policy, G4 prompts the *base* model once for m aspects. Each is only meaningful against its own starting point, which is how they are paired above.

> Every row here uses `zmax` so the controls are mutually comparable. Per task the best of the five fusion strategies can be higher — see the A1 table for the strategy sweep — so read this table for the *contrasts*, not for each arm's ceiling.

**B2 sampling check**: 3.00 distinct query texts per row out of 3 temperature samples (0.0% of rows produced m identical strings), so B2 really is m different retrieval paths and not a relabelled single-query arm.

