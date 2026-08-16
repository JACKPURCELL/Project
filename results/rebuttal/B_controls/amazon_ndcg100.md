# B/G controls — path count vs intent information: amazon (NDCG@100)

All rows use A1's label-free protocol on identical rows, fusion `zmax`. 2048 rows, paired bootstrap 10,000 resamples against INTENT-Q. Metric: **NDCG@100**.

| control | paths | intent info | trained | NDCG@100 (MACRO) | Δ vs INTENT-Q [95% CI] | p |
|---|---|---|---|---|---|---|
| no-generation floor | 1 | — | — | 0.0254 | -0.0371 [-0.0436, -0.0306] | 0.000 |
| base single-query | 1 | in prompt | no | 0.0376 | -0.0249 [-0.0305, -0.0196] | 0.000 |
| trained single-query | 1 | in prompt | yes | 0.0226 | -0.0400 [-0.0463, -0.0337] | 0.000 |
| B2 temperature multi-path | m | none | yes (single-query policy) | 0.0262 (range 0.0260–0.0265, 3 seeds) | -0.0363 [-0.0422, -0.0305] | 0.000 |
| G4 unlabelled decomposition | m | none | no | 0.0471 | -0.0155 [-0.0209, -0.0101] | 0.000 |
| B3 instruction variants | m | retriever instruction | no | 0.0220 | -0.0405 [-0.0469, -0.0342] | 0.000 |
| base per-intent | m | yes | no | 0.0423 | -0.0202 [-0.0254, -0.0151] | 0.000 |
| INTENT-Q | m | yes | yes | 0.0625 | — | — |

## The isolations

Each pair varies exactly one factor and holds the training state fixed, so none of them is confounded by "one arm was trained and the other was not".

- **m paths, **zero** intent information (same trained single-query policy, sampled m times, seed-averaged)**: 0.0262 vs 0.0226 = **+0.0037** [+0.0009, +0.0066], p=0.008
- **m paths **with** the explicit intent set (both zero-shot)**: 0.0423 vs 0.0376 = **+0.0047** [-0.0000, +0.0096], p=0.052
- **the explicit intent set vs an unlabelled decomposition (both zero-shot, both m paths)**: 0.0423 vs 0.0471 = **-0.0047** [-0.0102, +0.0007], p=0.088
- **decomposition after training (both trained, both intent-set-aware)**: 0.0625 vs 0.0226 = **+0.0400** [+0.0337, +0.0463], p=0.000

> B2 and G4 are **not** comparable to each other: B2 samples m times from the *trained* single-query policy, G4 prompts the *base* model once for m aspects. Each is only meaningful against its own starting point, which is how they are paired above.

> Every row here uses `zmax` so the controls are mutually comparable. Per task the best of the five fusion strategies can be higher — see the A1 table for the strategy sweep — so read this table for the *contrasts*, not for each arm's ceiling.

**B2 sampling check**: 3.84 distinct query texts per row out of 4 temperature samples (0.6% of rows produced m identical strings), so B2 really is m different retrieval paths and not a relabelled single-query arm.

