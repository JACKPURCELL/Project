# A1 / A2 / A3 — esci_full

- 8169 (sample, gold-intent) rows: the published protocol's own sample, reproduced from `np.random.default_rng(42)`.
- 95% CIs and p values: paired bootstrap over rows, 10,000 resamples. Greedy decoding throughout.

## Table A — the published protocol (ORACLE routing + gold target subset)

This is the paper's own table, with the second averaging convention (A2) and CIs (A3) added. Every row reads the ground-truth intent label twice: to pick which lane to score, and to decide which positives count.

| Arm | NDCG@10 (MACRO) | 95% CI | **NDCG@100 (MACRO)** | Nat.-freq wtd (N@10) | Recall@10 | Recall@100 | Δ vs single-query (N@10) | p | Δ vs no-generation (raw query) | p |
|---|---|---|---|---|---|---|---|---|---|---|
| no-generation (raw query) | 0.2545 | [0.2476, 0.2614] | **0.3829** | 0.4322 | 0.2565 | 0.6758 | +0.0220 [+0.0186, +0.0254] | 0.000 | — | — |
| base per-intent | 0.2040 | [0.1977, 0.2103] | **0.3054** | 0.3362 | 0.1983 | 0.5311 | -0.0286 [-0.0331, -0.0241] | 0.000 | -0.0506 [-0.0555, -0.0456] | 0.000 |
| base single-query | 0.1941 | [0.1880, 0.2003] | **0.3090** | 0.3313 | 0.1916 | 0.5656 | -0.0385 [-0.0422, -0.0348] | 0.000 | -0.0604 [-0.0648, -0.0561] | 0.000 |
| trained single-query | 0.2326 | [0.2259, 0.2393] | **0.3562** | 0.3938 | 0.2342 | 0.6382 | — | — | -0.0220 [-0.0254, -0.0186] | 0.000 |
| INTENT-Q | 0.2646 | [0.2576, 0.2716] | **0.3888** | 0.4328 | 0.2658 | 0.6709 | +0.0320 [+0.0282, +0.0358] | 0.000 | +0.0100 [+0.0075, +0.0126] | 0.000 |

> The CI here is over the *pooled* per-row NDCG@10, not over the macro; the macro column is the mean of the per-intent means, as published.

### B4 — the per-intent column, filled in for the single-query arms too

The published Beauty table leaves every single-query arm's per-intent cell as `n/a`. There is nothing to compute differently: a single-query arm returns one ranked list, and that list is scored separately on each intent's test subset — exactly what the MIND table already does. Filled in below for every arm and every task.

| Arm | exact | substitute | complement | MACRO |
|---|---|---|---|---|
| no-generation (raw query) | 0.5243 | 0.1436 | 0.0957 | 0.2545 |
| base per-intent | 0.4072 | 0.1120 | 0.0927 | 0.2040 |
| base single-query | 0.3981 | 0.1248 | 0.0595 | 0.1941 |
| trained single-query | 0.4756 | 0.1385 | 0.0836 | 0.2326 |
| INTENT-Q | 0.5241 | 0.1439 | 0.1257 | 0.2646 |

Same table at **NDCG@100**, where a full catalogue actually has resolution:

| Arm | exact | substitute | complement | MACRO |
|---|---|---|---|---|
| no-generation (raw query) | 0.6380 | 0.3059 | 0.2047 | 0.3829 |
| base per-intent | 0.5205 | 0.2314 | 0.1642 | 0.3054 |
| base single-query | 0.5140 | 0.2646 | 0.1485 | 0.3090 |
| trained single-query | 0.5932 | 0.2906 | 0.1848 | 0.3562 |
| INTENT-Q | 0.6374 | 0.3059 | 0.2230 | 0.3888 |

## Table B — A1: no intent label is read anywhere

Every lane is generated for every sample, the m lists are fused, and the result is scored against the union of the query's E/S/C positives. The last row keeps the gold label for routing only — its targets are the same as every other row here, so it *is* comparable, unlike Table A.

| Arm | Fusion | NDCG@10 (MACRO) | **NDCG@100 (MACRO)** | Nat.-freq wtd (N@10) | Recall@10 | Recall@100 | MRR | HR@10 | Δ vs single-query (N@10) [95% CI] | p | Δ vs no-generation (raw query) | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no-generation (raw query) | — | 0.5675 | **0.6380** | 0.5675 | 0.2864 | 0.7215 | 0.7745 | 0.9188 | +0.0446 [+0.0407, +0.0483] | 0.000 | — | — |
| base per-intent | rrf60 | 0.4366 | **0.5210** | 0.4366 | 0.2186 | 0.6175 | 0.6240 | 0.8160 | -0.0864 [-0.0909, -0.0815] | 0.000 | -0.1309 | 0.000 |
| base per-intent | rrf10 | 0.4334 | **0.5134** | 0.4334 | 0.2157 | 0.6073 | 0.6308 | 0.8215 | -0.0896 [-0.0941, -0.0850] | 0.000 | -0.1342 | 0.000 |
| base per-intent | interleave | 0.3592 | **0.4710** | 0.3592 | 0.1857 | 0.5899 | 0.5311 | 0.8145 | -0.1638 [-0.1685, -0.1590] | 0.000 | -0.2084 | 0.000 |
| base per-intent | zmax | 0.3990 | **0.4911** | 0.3990 | 0.2028 | 0.5911 | 0.5772 | 0.7929 | -0.1240 [-0.1289, -0.1190] | 0.000 | -0.1686 | 0.000 |
| base per-intent | budget_split | 0.2816 | **0.3625** | 0.2816 | 0.1401 | 0.4510 | 0.4300 | 0.6019 | -0.2413 [-0.2478, -0.2349] | 0.000 | -0.2859 | 0.000 |
| base single-query | — | 0.4434 | **0.5229** | 0.4434 | 0.2206 | 0.6143 | 0.6267 | 0.8043 | -0.0796 [-0.0842, -0.0749] | 0.000 | -0.1242 | 0.000 |
| trained single-query | — | 0.5230 | **0.5965** | 0.5230 | 0.2623 | 0.6834 | 0.7240 | 0.8928 | — | — | -0.0446 | 0.000 |
| INTENT-Q | rrf60 | 0.5596 | **0.6335** | 0.5596 | 0.2843 | 0.7214 | 0.7575 | 0.9181 | +0.0366 [+0.0329, +0.0405] | 0.000 | -0.0079 | 0.000 |
| INTENT-Q | rrf10 | 0.5655 | **0.6340** | 0.5655 | 0.2865 | 0.7174 | 0.7679 | 0.9240 | +0.0426 [+0.0388, +0.0463] | 0.000 | -0.0020 | 0.016 |
| INTENT-Q | interleave | 0.5266 | **0.6103** | 0.5266 | 0.2705 | 0.7076 | 0.7152 | 0.9196 | +0.0036 [-0.0004, +0.0076] | 0.078 | -0.0409 | 0.000 |
| INTENT-Q | zmax | 0.5437 | **0.6197** | 0.5437 | 0.2763 | 0.7077 | 0.7450 | 0.9100 | +0.0208 [+0.0167, +0.0248] | 0.000 | -0.0238 | 0.000 |
| INTENT-Q | budget_split | 0.4794 | **0.5540** | 0.4794 | 0.2417 | 0.6416 | 0.6746 | 0.8465 | -0.0436 [-0.0487, -0.0385] | 0.000 | -0.0882 | 0.000 |
| INTENT-Q + ORACLE routing | oracle-route | 0.5364 | **0.6085** | 0.5634 | 0.2707 | 0.6935 | 0.7366 | 0.8944 | +0.0134 [+0.0090, +0.0178] | 0.000 | -0.0312 | 0.000 |

## How much of the published number comes from the oracle

| | NDCG@10 (MACRO) |
|---|---|
| INTENT-Q + best fusion (`rrf10`), no labels | 0.5655 |
| INTENT-Q + ORACLE routing, same targets | 0.5364 |
| **routing-oracle gap** | **-0.0292** |
| INTENT-Q, published protocol (routing + gold targets) | 0.2646 |

Routing-oracle gap, paired: **-0.0292** [-0.0319, -0.0264], p=0.000 on NDCG@10; **-0.0255** [-0.0277, -0.0234], p=0.000 on NDCG@100.

| | NDCG@10 | NDCG@100 |
|---|---|---|
| INTENT-Q + best fusion (`rrf10`) | 0.5655 | 0.6340 |
| INTENT-Q + ORACLE routing | 0.5364 | 0.6085 |
| INTENT-Q, published protocol | 0.2646 | 0.3888 |

> **Not a subtraction.** On this task the gold label also picks *which positives count*, so the published number is computed against a different (smaller) target set and is not on the same scale as the rows above. Only the routing gap is a like-for-like difference; the published column is reported beside it, not subtracted from it.

INTENT-Q + `rrf10` vs trained single-query, no labels either side: **+0.0426** [+0.0388, +0.0463], p=0.000, 4215 up / 2856 down / 1098 tied of 8169.

INTENT-Q + `rrf10` vs the no-generation floor: **-0.0020** [-0.0036, -0.0003], p=0.016, 2982 up / 3024 down / 2163 tied.

## Which lane supplies the best hit (diagnostic)

`# ORACLE — diagnostic only`: the *rows* are grouped by gold intent. The fusion itself never saw a label.

> On ESCI every query appears in all three strata with the same fused list and the same union target set, so the three rows are identical by construction — read any one of them as the per-query distribution.

| gold intent | exact | substitute | complement | none |
|---|---|---|---|---|
| exact | 23.5% | 2.4% | 73.9% | 0.2% |
| substitute | 23.5% | 2.4% | 73.9% | 0.2% |
| complement | 23.5% | 2.4% | 73.9% | 0.2% |

