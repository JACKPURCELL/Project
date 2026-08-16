# A1 / A2 / A3 — esci

- 1200 (sample, gold-intent) rows: the published protocol's own sample, reproduced from `np.random.default_rng(42)`.
- 95% CIs and p values: paired bootstrap over rows, 10,000 resamples. Greedy decoding throughout.

## Table A — the published protocol (ORACLE routing + gold target subset)

This is the paper's own table, with the second averaging convention (A2) and CIs (A3) added. Every row reads the ground-truth intent label twice: to pick which lane to score, and to decide which positives count.

| Arm | NDCG@10 (MACRO) | 95% CI | **NDCG@100 (MACRO)** | Nat.-freq wtd (N@10) | Recall@10 | Recall@100 | Δ vs single-query (N@10) | p | Δ vs no-generation (raw query) | p |
|---|---|---|---|---|---|---|---|---|---|---|
| no-generation (raw query) | 0.2532 | [0.2353, 0.2709] | **0.3820** | 0.4350 | 0.2511 | 0.6715 | +0.0228 [+0.0140, +0.0318] | 0.000 | — | — |
| base per-intent | 0.2040 | [0.1873, 0.2207] | **0.3014** | 0.3306 | 0.1982 | 0.5156 | -0.0263 [-0.0387, -0.0142] | 0.000 | -0.0491 [-0.0630, -0.0355] | 0.000 |
| base single-query | 0.1893 | [0.1735, 0.2055] | **0.2957** | 0.3230 | 0.1824 | 0.5315 | -0.0411 [-0.0525, -0.0300] | 0.000 | -0.0639 [-0.0768, -0.0517] | 0.000 |
| trained single-query | 0.2304 | [0.2130, 0.2478] | **0.3526** | 0.3928 | 0.2303 | 0.6276 | — | — | -0.0228 [-0.0318, -0.0140] | 0.000 |
| INTENT-Q | 0.2646 | [0.2462, 0.2831] | **0.3853** | 0.4368 | 0.2629 | 0.6559 | +0.0342 [+0.0244, +0.0445] | 0.000 | +0.0114 [+0.0047, +0.0185] | 0.001 |
| b3_instr | 0.2445 | [0.2270, 0.2619] | **0.3621** | 0.3873 | 0.2504 | 0.6353 | +0.0141 [+0.0066, +0.0218] | 0.000 | -0.0087 [-0.0198, +0.0024] | 0.130 |
| b5_trivial | 0.2586 | [0.2403, 0.2770] | **0.3786** | 0.4352 | 0.2510 | 0.6397 | +0.0283 [+0.0188, +0.0379] | 0.000 | +0.0054 [-0.0015, +0.0124] | 0.121 |

> The CI here is over the *pooled* per-row NDCG@10, not over the macro; the macro column is the mean of the per-intent means, as published.

### B4 — the per-intent column, filled in for the single-query arms too

The published Beauty table leaves every single-query arm's per-intent cell as `n/a`. There is nothing to compute differently: a single-query arm returns one ranked list, and that list is scored separately on each intent's test subset — exactly what the MIND table already does. Filled in below for every arm and every task.

| Arm | exact | substitute | complement | MACRO |
|---|---|---|---|---|
| no-generation (raw query) | 0.5277 | 0.1457 | 0.0862 | 0.2532 |
| base per-intent | 0.3957 | 0.1272 | 0.0893 | 0.2040 |
| base single-query | 0.3873 | 0.1248 | 0.0558 | 0.1893 |
| trained single-query | 0.4754 | 0.1348 | 0.0809 | 0.2304 |
| INTENT-Q | 0.5290 | 0.1455 | 0.1192 | 0.2646 |
| b3_instr | 0.4680 | 0.1300 | 0.1354 | 0.2445 |
| b5_trivial | 0.5273 | 0.1461 | 0.1025 | 0.2586 |

Same table at **NDCG@100**, where a full catalogue actually has resolution:

| Arm | exact | substitute | complement | MACRO |
|---|---|---|---|---|
| no-generation (raw query) | 0.6428 | 0.3036 | 0.1997 | 0.3820 |
| base per-intent | 0.5090 | 0.2396 | 0.1557 | 0.3014 |
| base single-query | 0.4953 | 0.2557 | 0.1360 | 0.2957 |
| trained single-query | 0.5951 | 0.2828 | 0.1799 | 0.3526 |
| INTENT-Q | 0.6427 | 0.3031 | 0.2102 | 0.3853 |
| b3_instr | 0.5842 | 0.2674 | 0.2348 | 0.3621 |
| b5_trivial | 0.6427 | 0.3034 | 0.1898 | 0.3786 |

## Table B — A1: no intent label is read anywhere

Every lane is generated for every sample, the m lists are fused, and the result is scored against the union of the query's E/S/C positives. The last row keeps the gold label for routing only — its targets are the same as every other row here, so it *is* comparable, unlike Table A.

| Arm | Fusion | NDCG@10 (MACRO) | **NDCG@100 (MACRO)** | Nat.-freq wtd (N@10) | Recall@10 | Recall@100 | MRR | HR@10 | Δ vs single-query (N@10) [95% CI] | p | Δ vs no-generation (raw query) | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no-generation (raw query) | — | 0.5597 | **0.6296** | 0.5597 | 0.2777 | 0.7124 | 0.7559 | 0.8975 | +0.0489 [+0.0391, +0.0589] | 0.000 | — | — |
| base per-intent | rrf60 | 0.4212 | **0.5087** | 0.4212 | 0.2075 | 0.6074 | 0.6082 | 0.8125 | -0.0897 [-0.1018, -0.0774] | 0.000 | -0.1385 | 0.000 |
| base per-intent | rrf10 | 0.4214 | **0.4998** | 0.4214 | 0.2077 | 0.5940 | 0.6086 | 0.8175 | -0.0895 [-0.1016, -0.0775] | 0.000 | -0.1384 | 0.000 |
| base per-intent | interleave | 0.3449 | **0.4574** | 0.3449 | 0.1767 | 0.5771 | 0.5130 | 0.8025 | -0.1660 [-0.1790, -0.1532] | 0.000 | -0.2148 | 0.000 |
| base per-intent | zmax | 0.3808 | **0.4773** | 0.3808 | 0.1905 | 0.5807 | 0.5428 | 0.7825 | -0.1301 [-0.1434, -0.1167] | 0.000 | -0.1789 | 0.000 |
| base per-intent | budget_split | 0.2695 | **0.3432** | 0.2695 | 0.1312 | 0.4293 | 0.4112 | 0.6025 | -0.2414 [-0.2589, -0.2239] | 0.000 | -0.2902 | 0.000 |
| base single-query | — | 0.4327 | **0.4977** | 0.4327 | 0.2065 | 0.5791 | 0.6148 | 0.7750 | -0.0782 [-0.0920, -0.0644] | 0.000 | -0.1270 | 0.000 |
| trained single-query | — | 0.5109 | **0.5847** | 0.5109 | 0.2500 | 0.6705 | 0.7023 | 0.8700 | — | — | -0.0489 | 0.000 |
| INTENT-Q | rrf60 | 0.5580 | **0.6280** | 0.5580 | 0.2802 | 0.7154 | 0.7475 | 0.9050 | +0.0471 [+0.0373, +0.0574] | 0.000 | -0.0017 | 0.453 |
| INTENT-Q | rrf10 | 0.5629 | **0.6285** | 0.5629 | 0.2820 | 0.7119 | 0.7548 | 0.9175 | +0.0521 [+0.0424, +0.0621] | 0.000 | +0.0032 | 0.059 |
| INTENT-Q | interleave | 0.5308 | **0.6080** | 0.5308 | 0.2693 | 0.7034 | 0.7073 | 0.9025 | +0.0199 [+0.0090, +0.0311] | 0.000 | -0.0289 | 0.000 |
| INTENT-Q | zmax | 0.5461 | **0.6165** | 0.5461 | 0.2754 | 0.7027 | 0.7438 | 0.9050 | +0.0352 [+0.0246, +0.0460] | 0.000 | -0.0137 | 0.000 |
| INTENT-Q | budget_split | 0.4945 | **0.5566** | 0.4945 | 0.2483 | 0.6396 | 0.6805 | 0.8650 | -0.0164 [-0.0303, -0.0023] | 0.019 | -0.0652 | 0.000 |
| b3_instr | rrf60 | 0.4848 | **0.5667** | 0.4848 | 0.2379 | 0.6607 | 0.6634 | 0.8450 | -0.0260 [-0.0326, -0.0194] | 0.000 | -0.0749 | 0.000 |
| b3_instr | rrf10 | 0.4904 | **0.5696** | 0.4904 | 0.2405 | 0.6625 | 0.6789 | 0.8500 | -0.0204 [-0.0262, -0.0146] | 0.000 | -0.0693 | 0.000 |
| b3_instr | interleave | 0.4724 | **0.5590** | 0.4724 | 0.2322 | 0.6568 | 0.6783 | 0.8525 | -0.0385 [-0.0452, -0.0316] | 0.000 | -0.0873 | 0.000 |
| b3_instr | zmax | 0.4935 | **0.5670** | 0.4935 | 0.2437 | 0.6564 | 0.6860 | 0.8625 | -0.0174 [-0.0237, -0.0112] | 0.000 | -0.0662 | 0.000 |
| b3_instr | budget_split | 0.4599 | **0.5321** | 0.4599 | 0.2233 | 0.6166 | 0.6594 | 0.8200 | -0.0510 [-0.0611, -0.0412] | 0.000 | -0.0998 | 0.000 |
| g4_decompose | rrf60 | 0.4616 | **0.5334** | 0.4616 | 0.2289 | 0.6228 | 0.6369 | 0.8100 | -0.0492 [-0.0616, -0.0368] | 0.000 | -0.0981 | 0.000 |
| g4_decompose | rrf10 | 0.4587 | **0.5289** | 0.4587 | 0.2281 | 0.6164 | 0.6375 | 0.8175 | -0.0522 [-0.0644, -0.0400] | 0.000 | -0.1011 | 0.000 |
| g4_decompose | interleave | 0.4194 | **0.5038** | 0.4194 | 0.2111 | 0.6028 | 0.6137 | 0.8125 | -0.0915 [-0.1044, -0.0783] | 0.000 | -0.1404 | 0.000 |
| g4_decompose | zmax | 0.4398 | **0.5148** | 0.4398 | 0.2203 | 0.6058 | 0.6165 | 0.8075 | -0.0711 [-0.0841, -0.0582] | 0.000 | -0.1199 | 0.000 |
| g4_decompose | budget_split | 0.4197 | **0.4911** | 0.4197 | 0.2042 | 0.5784 | 0.5903 | 0.7675 | -0.0912 [-0.1051, -0.0776] | 0.000 | -0.1400 | 0.000 |
| b5_trivial | rrf60 | 0.5345 | **0.6155** | 0.5345 | 0.2680 | 0.7119 | 0.7124 | 0.8950 | +0.0237 [+0.0138, +0.0340] | 0.000 | -0.0252 | 0.000 |
| b5_trivial | rrf10 | 0.5542 | **0.6197** | 0.5542 | 0.2763 | 0.7028 | 0.7505 | 0.8975 | +0.0433 [+0.0338, +0.0533] | 0.000 | -0.0055 | 0.004 |
| b5_trivial | interleave | 0.4587 | **0.5637** | 0.4587 | 0.2379 | 0.6808 | 0.6234 | 0.8950 | -0.0522 [-0.0631, -0.0412] | 0.000 | -0.1010 | 0.000 |
| b5_trivial | zmax | 0.5197 | **0.5922** | 0.5197 | 0.2601 | 0.6809 | 0.7156 | 0.8775 | +0.0088 [-0.0015, +0.0194] | 0.098 | -0.0401 | 0.000 |
| b5_trivial | budget_split | 0.3584 | **0.4294** | 0.3584 | 0.1753 | 0.5131 | 0.5292 | 0.6925 | -0.1524 [-0.1679, -0.1372] | 0.000 | -0.2013 | 0.000 |
| b2_t10_s0 | rrf60 | 0.5340 | **0.6038** | 0.5340 | 0.2641 | 0.6892 | 0.7309 | 0.8875 | +0.0231 [+0.0179, +0.0286] | 0.000 | -0.0257 | 0.000 |
| b2_t10_s0 | rrf10 | 0.5340 | **0.6030** | 0.5340 | 0.2654 | 0.6883 | 0.7263 | 0.8900 | +0.0231 [+0.0178, +0.0286] | 0.000 | -0.0257 | 0.000 |
| b2_t10_s0 | interleave | 0.5249 | **0.5985** | 0.5249 | 0.2604 | 0.6826 | 0.7228 | 0.8875 | +0.0140 [+0.0082, +0.0202] | 0.000 | -0.0348 | 0.000 |
| b2_t10_s0 | zmax | 0.5323 | **0.6013** | 0.5323 | 0.2641 | 0.6832 | 0.7237 | 0.8850 | +0.0215 [+0.0153, +0.0280] | 0.000 | -0.0274 | 0.000 |
| b2_t10_s0 | budget_split | 0.5260 | **0.5919** | 0.5260 | 0.2600 | 0.6728 | 0.7198 | 0.8775 | +0.0151 [+0.0086, +0.0219] | 0.000 | -0.0337 | 0.000 |
| b2_t10_s1 | rrf60 | 0.5276 | **0.6012** | 0.5276 | 0.2596 | 0.6883 | 0.7295 | 0.8875 | +0.0167 [+0.0114, +0.0221] | 0.000 | -0.0322 | 0.000 |
| b2_t10_s1 | rrf10 | 0.5280 | **0.6013** | 0.5280 | 0.2599 | 0.6884 | 0.7273 | 0.8950 | +0.0171 [+0.0118, +0.0226] | 0.000 | -0.0317 | 0.000 |
| b2_t10_s1 | interleave | 0.5201 | **0.5967** | 0.5201 | 0.2585 | 0.6846 | 0.7142 | 0.8900 | +0.0093 [+0.0034, +0.0153] | 0.002 | -0.0396 | 0.000 |
| b2_t10_s1 | zmax | 0.5293 | **0.6012** | 0.5293 | 0.2626 | 0.6859 | 0.7230 | 0.8975 | +0.0184 [+0.0122, +0.0249] | 0.000 | -0.0304 | 0.000 |
| b2_t10_s1 | budget_split | 0.5188 | **0.5901** | 0.5188 | 0.2552 | 0.6761 | 0.7068 | 0.8675 | +0.0079 [+0.0015, +0.0148] | 0.016 | -0.0409 | 0.000 |
| b2_t10_s2 | rrf60 | 0.5252 | **0.5991** | 0.5252 | 0.2611 | 0.6881 | 0.7120 | 0.8950 | +0.0143 [+0.0088, +0.0200] | 0.000 | -0.0345 | 0.000 |
| b2_t10_s2 | rrf10 | 0.5248 | **0.5994** | 0.5248 | 0.2606 | 0.6879 | 0.7123 | 0.9000 | +0.0139 [+0.0084, +0.0197] | 0.000 | -0.0349 | 0.000 |
| b2_t10_s2 | interleave | 0.5201 | **0.5984** | 0.5201 | 0.2569 | 0.6860 | 0.7248 | 0.9000 | +0.0092 [+0.0034, +0.0151] | 0.002 | -0.0396 | 0.000 |
| b2_t10_s2 | zmax | 0.5280 | **0.6010** | 0.5280 | 0.2618 | 0.6847 | 0.7279 | 0.8925 | +0.0172 [+0.0110, +0.0237] | 0.000 | -0.0317 | 0.000 |
| b2_t10_s2 | budget_split | 0.5139 | **0.5877** | 0.5139 | 0.2522 | 0.6725 | 0.7089 | 0.8600 | +0.0031 [-0.0034, +0.0096] | 0.351 | -0.0458 | 0.000 |
| INTENT-Q + ORACLE routing | oracle-route | 0.5321 | **0.5970** | 0.5588 | 0.2651 | 0.6783 | 0.7207 | 0.8808 | +0.0213 [+0.0091, +0.0335] | 0.001 | -0.0276 | 0.000 |

## How much of the published number comes from the oracle

| | NDCG@10 (MACRO) |
|---|---|
| INTENT-Q + best fusion (`rrf10`), no labels | 0.5629 |
| INTENT-Q + ORACLE routing, same targets | 0.5321 |
| **routing-oracle gap** | **-0.0308** |
| INTENT-Q, published protocol (routing + gold targets) | 0.2646 |

Routing-oracle gap, paired: **-0.0308** [-0.0390, -0.0229], p=0.000 on NDCG@10; **-0.0315** [-0.0390, -0.0243], p=0.000 on NDCG@100.

| | NDCG@10 | NDCG@100 |
|---|---|---|
| INTENT-Q + best fusion (`rrf10`) | 0.5629 | 0.6285 |
| INTENT-Q + ORACLE routing | 0.5321 | 0.5970 |
| INTENT-Q, published protocol | 0.2646 | 0.3853 |

> **Not a subtraction.** On this task the gold label also picks *which positives count*, so the published number is computed against a different (smaller) target set and is not on the same scale as the rows above. Only the routing gap is a like-for-like difference; the published column is reported beside it, not subtracted from it.

INTENT-Q + `rrf10` vs trained single-query, no labels either side: **+0.0521** [+0.0424, +0.0621], p=0.000, 669 up / 351 down / 180 tied of 1200.

INTENT-Q + `rrf10` vs the no-generation floor: **+0.0032** [-0.0001, +0.0065], p=0.059, 501 up / 357 down / 342 tied.

## Which lane supplies the best hit (diagnostic)

`# ORACLE — diagnostic only`: the *rows* are grouped by gold intent. The fusion itself never saw a label.

> On ESCI every query appears in all three strata with the same fused list and the same union target set, so the three rows are identical by construction — read any one of them as the per-query distribution.

| gold intent | exact | substitute | complement | none |
|---|---|---|---|---|
| exact | 23.5% | 2.0% | 74.2% | 0.2% |
| substitute | 23.5% | 2.0% | 74.2% | 0.2% |
| complement | 23.5% | 2.0% | 74.2% | 0.2% |

