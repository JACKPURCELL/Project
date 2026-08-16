# B/G controls — path count vs intent information: mind (NDCG@100)

All rows use A1's label-free protocol on identical rows, fusion `zmax`. 2048 rows, paired bootstrap 10,000 resamples against INTENT-Q. Metric: **NDCG@100**.

| control | paths | intent info | trained | NDCG@100 (MACRO) | Δ vs INTENT-Q [95% CI] | p |
|---|---|---|---|---|---|---|
| no-generation floor | 1 | — | — | 0.4859 | -0.0489 [-0.0612, -0.0372] | 0.000 |
| base single-query | 1 | in prompt | no | 0.4865 | -0.0483 [-0.0579, -0.0387] | 0.000 |
| trained single-query | 1 | in prompt | yes | 0.5074 | -0.0275 [-0.0372, -0.0177] | 0.000 |
| B2 temperature multi-path | m | none | yes (single-query policy) | 0.5246 (range 0.5236–0.5256, 3 seeds) | -0.0102 [-0.0193, -0.0012] | 0.026 |
| G4 unlabelled decomposition | m | none | no | 0.4891 | -0.0458 [-0.0569, -0.0350] | 0.000 |
| B3 instruction variants | m | retriever instruction | no | 0.5029 | -0.0319 [-0.0420, -0.0219] | 0.000 |
| base per-intent | m | yes | no | 0.5136 | -0.0212 [-0.0286, -0.0140] | 0.000 |
| INTENT-Q | m | yes | yes | 0.5348 | — | — |

## The isolations

Each pair varies exactly one factor and holds the training state fixed, so none of them is confounded by "one arm was trained and the other was not".

- **m paths, **zero** intent information (same trained single-query policy, sampled m times, seed-averaged)**: 0.5246 vs 0.5074 = **+0.0173** [+0.0126, +0.0221], p=0.000
- **m paths **with** the explicit intent set (both zero-shot)**: 0.5136 vs 0.4865 = **+0.0271** [+0.0183, +0.0361], p=0.000
- **the explicit intent set vs an unlabelled decomposition (both zero-shot, both m paths)**: 0.5136 vs 0.4891 = **+0.0245** [+0.0143, +0.0347], p=0.000
- **decomposition after training (both trained, both intent-set-aware)**: 0.5348 vs 0.5074 = **+0.0275** [+0.0177, +0.0372], p=0.000

> B2 and G4 are **not** comparable to each other: B2 samples m times from the *trained* single-query policy, G4 prompts the *base* model once for m aspects. Each is only meaningful against its own starting point, which is how they are paired above.

> Every row here uses `zmax` so the controls are mutually comparable. Per task the best of the five fusion strategies can be higher — see the A1 table for the strategy sweep — so read this table for the *contrasts*, not for each arm's ceiling.

**B2 sampling check**: 4.00 distinct query texts per row out of 4 temperature samples (0.0% of rows produced m identical strings), so B2 really is m different retrieval paths and not a relabelled single-query arm.

