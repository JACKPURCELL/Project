# B/G controls — path count vs intent information: mind (NDCG@10)

All rows use A1's label-free protocol on identical rows, fusion `zmax`. 2048 rows, paired bootstrap 10,000 resamples against INTENT-Q. Metric: **NDCG@10**.

| control | paths | intent info | trained | NDCG@10 (MACRO) | Δ vs INTENT-Q [95% CI] | p |
|---|---|---|---|---|---|---|
| no-generation floor | 1 | — | — | 0.3839 | -0.0588 [-0.0731, -0.0453] | 0.000 |
| base single-query | 1 | in prompt | no | 0.3823 | -0.0604 [-0.0720, -0.0489] | 0.000 |
| trained single-query | 1 | in prompt | yes | 0.4084 | -0.0343 [-0.0457, -0.0228] | 0.000 |
| B2 temperature multi-path | m | none | yes (single-query policy) | 0.4304 (range 0.4287–0.4322, 3 seeds) | -0.0123 [-0.0228, -0.0015] | 0.022 |
| G4 unlabelled decomposition | m | none | no | 0.3905 | -0.0523 [-0.0656, -0.0392] | 0.000 |
| B3 instruction variants | m | retriever instruction | no | 0.4052 | -0.0376 [-0.0494, -0.0257] | 0.000 |
| base per-intent | m | yes | no | 0.4190 | -0.0238 [-0.0325, -0.0151] | 0.000 |
| INTENT-Q | m | yes | yes | 0.4428 | — | — |

## The isolations

Each pair varies exactly one factor and holds the training state fixed, so none of them is confounded by "one arm was trained and the other was not".

- **m paths, **zero** intent information (same trained single-query policy, sampled m times, seed-averaged)**: 0.4304 vs 0.4084 = **+0.0220** [+0.0162, +0.0281], p=0.000
- **m paths **with** the explicit intent set (both zero-shot)**: 0.4190 vs 0.3823 = **+0.0366** [+0.0260, +0.0474], p=0.000
- **the explicit intent set vs an unlabelled decomposition (both zero-shot, both m paths)**: 0.4190 vs 0.3905 = **+0.0285** [+0.0163, +0.0409], p=0.000
- **decomposition after training (both trained, both intent-set-aware)**: 0.4428 vs 0.4084 = **+0.0343** [+0.0228, +0.0457], p=0.000

> B2 and G4 are **not** comparable to each other: B2 samples m times from the *trained* single-query policy, G4 prompts the *base* model once for m aspects. Each is only meaningful against its own starting point, which is how they are paired above.

> Every row here uses `zmax` so the controls are mutually comparable. Per task the best of the five fusion strategies can be higher — see the A1 table for the strategy sweep — so read this table for the *contrasts*, not for each arm's ceiling.

**B2 sampling check**: 4.00 distinct query texts per row out of 4 temperature samples (0.0% of rows produced m identical strings), so B2 really is m different retrieval paths and not a relabelled single-query arm.

