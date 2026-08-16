# B/G controls — path count vs intent information: amazon (NDCG@10)

All rows use A1's label-free protocol on identical rows, fusion `zmax`. 2048 rows, paired bootstrap 10,000 resamples against INTENT-Q. Metric: **NDCG@10**.

| control | paths | intent info | trained | NDCG@10 (MACRO) | Δ vs INTENT-Q [95% CI] | p |
|---|---|---|---|---|---|---|
| no-generation floor | 1 | — | — | 0.0109 | -0.0278 [-0.0342, -0.0215] | 0.000 |
| base single-query | 1 | in prompt | no | 0.0227 | -0.0160 [-0.0215, -0.0108] | 0.000 |
| trained single-query | 1 | in prompt | yes | 0.0107 | -0.0280 [-0.0344, -0.0217] | 0.000 |
| B2 temperature multi-path | m | none | yes (single-query policy) | 0.0127 (range 0.0126–0.0128, 3 seeds) | -0.0260 [-0.0318, -0.0204] | 0.000 |
| G4 unlabelled decomposition | m | none | no | 0.0243 | -0.0144 [-0.0199, -0.0090] | 0.000 |
| B3 instruction variants | m | retriever instruction | no | 0.0107 | -0.0280 [-0.0343, -0.0218] | 0.000 |
| base per-intent | m | yes | no | 0.0271 | -0.0116 [-0.0169, -0.0066] | 0.000 |
| INTENT-Q | m | yes | yes | 0.0387 | — | — |

## The isolations

Each pair varies exactly one factor and holds the training state fixed, so none of them is confounded by "one arm was trained and the other was not".

- **m paths, **zero** intent information (same trained single-query policy, sampled m times, seed-averaged)**: 0.0127 vs 0.0107 = **+0.0020** [-0.0010, +0.0050], p=0.187
- **m paths **with** the explicit intent set (both zero-shot)**: 0.0271 vs 0.0227 = **+0.0044** [-0.0002, +0.0092], p=0.062
- **the explicit intent set vs an unlabelled decomposition (both zero-shot, both m paths)**: 0.0271 vs 0.0243 = **+0.0028** [-0.0026, +0.0082], p=0.318
- **decomposition after training (both trained, both intent-set-aware)**: 0.0387 vs 0.0107 = **+0.0280** [+0.0217, +0.0344], p=0.000

> B2 and G4 are **not** comparable to each other: B2 samples m times from the *trained* single-query policy, G4 prompts the *base* model once for m aspects. Each is only meaningful against its own starting point, which is how they are paired above.

> Every row here uses `zmax` so the controls are mutually comparable. Per task the best of the five fusion strategies can be higher — see the A1 table for the strategy sweep — so read this table for the *contrasts*, not for each arm's ceiling.

**B2 sampling check**: 3.84 distinct query texts per row out of 4 temperature samples (0.6% of rows produced m identical strings), so B2 really is m different retrieval paths and not a relabelled single-query arm.

