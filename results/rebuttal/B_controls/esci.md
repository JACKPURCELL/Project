# B/G controls — path count vs intent information: esci (NDCG@10)

All rows use A1's label-free protocol on identical rows, fusion `zmax`. 1200 rows, paired bootstrap 10,000 resamples against INTENT-Q. Metric: **NDCG@10**.

| control | paths | intent info | trained | NDCG@10 (MACRO) | Δ vs INTENT-Q [95% CI] | p |
|---|---|---|---|---|---|---|
| no-generation floor | 1 | — | — | 0.5597 | +0.0137 [+0.0071, +0.0205] | 0.000 |
| base single-query | 1 | in prompt | no | 0.4327 | -0.1134 [-0.1295, -0.0977] | 0.000 |
| trained single-query | 1 | in prompt | yes | 0.5109 | -0.0352 [-0.0460, -0.0246] | 0.000 |
| B2 temperature multi-path | m | none | yes (single-query policy) | 0.5299 (range 0.5280–0.5323, 3 seeds) | -0.0162 [-0.0253, -0.0073] | 0.001 |
| G4 unlabelled decomposition | m | none | no | 0.4398 | -0.1063 [-0.1191, -0.0938] | 0.000 |
| B3 instruction variants | m | retriever instruction | no | 0.4935 | -0.0526 [-0.0630, -0.0425] | 0.000 |
| base per-intent | m | yes | no | 0.3808 | -0.1652 [-0.1796, -0.1514] | 0.000 |
| INTENT-Q | m | yes | yes | 0.5461 | — | — |

## The isolations

Each pair varies exactly one factor and holds the training state fixed, so none of them is confounded by "one arm was trained and the other was not".

- **m paths, **zero** intent information (same trained single-query policy, sampled m times, seed-averaged)**: 0.5299 vs 0.5109 = **+0.0190** [+0.0135, +0.0249], p=0.000
- **m paths **with** the explicit intent set (both zero-shot)**: 0.3808 vs 0.4327 = **-0.0519** [-0.0662, -0.0374], p=0.000
- **the explicit intent set vs an unlabelled decomposition (both zero-shot, both m paths)**: 0.3808 vs 0.4398 = **-0.0590** [-0.0729, -0.0452], p=0.000
- **decomposition after training (both trained, both intent-set-aware)**: 0.5461 vs 0.5109 = **+0.0352** [+0.0246, +0.0460], p=0.000

> B2 and G4 are **not** comparable to each other: B2 samples m times from the *trained* single-query policy, G4 prompts the *base* model once for m aspects. Each is only meaningful against its own starting point, which is how they are paired above.

> Every row here uses `zmax` so the controls are mutually comparable. Per task the best of the five fusion strategies can be higher — see the A1 table for the strategy sweep — so read this table for the *contrasts*, not for each arm's ceiling.

**B2 sampling check**: 3.00 distinct query texts per row out of 3 temperature samples (0.0% of rows produced m identical strings), so B2 really is m different retrieval paths and not a relabelled single-query arm.

