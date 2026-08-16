# A1 / A2 / A3 — amazon

- 2048 (sample, gold-intent) rows: the published protocol's own sample, reproduced from `np.random.default_rng(42)`.
- 95% CIs and p values: paired bootstrap over rows, 10,000 resamples. Greedy decoding throughout.

## Table A — the published protocol (ORACLE routing + gold target subset)

This is the paper's own table, with the second averaging convention (A2) and CIs (A3) added. Every row reads the ground-truth intent label twice: to pick which lane to score, and to decide which positives count.

| Arm | NDCG@10 (MACRO) | 95% CI | **NDCG@100 (MACRO)** | Nat.-freq wtd (N@10) | Recall@10 | Recall@100 | Δ vs single-query (N@10) | p | Δ vs no-generation (concat-ctx) | p |
|---|---|---|---|---|---|---|---|---|---|---|
| no-generation (concat-ctx) | 0.0109 | [0.0077, 0.0144] | **0.0254** | 0.0085 | 0.0220 | 0.0962 | +0.0002 [-0.0045, +0.0049] | 0.930 | — | — |
| base per-intent | 0.0218 | [0.0167, 0.0273] | **0.0380** | 0.0164 | 0.0376 | 0.1191 | +0.0111 [+0.0057, +0.0167] | 0.000 | +0.0109 [+0.0055, +0.0166] | 0.000 |
| base single-query | 0.0227 | [0.0177, 0.0278] | **0.0376** | 0.0183 | 0.0439 | 0.1226 | +0.0119 [+0.0070, +0.0170] | 0.000 | +0.0117 [+0.0063, +0.0173] | 0.000 |
| trained single-query | 0.0107 | [0.0075, 0.0143] | **0.0226** | 0.0090 | 0.0215 | 0.0830 | — | — | -0.0002 [-0.0049, +0.0045] | 0.930 |
| INTENT-Q | 0.0380 | [0.0314, 0.0447] | **0.0590** | 0.0315 | 0.0693 | 0.1792 | +0.0273 [+0.0206, +0.0340] | 0.000 | +0.0270 [+0.0204, +0.0337] | 0.000 |
| b3_instr | 0.0100 | [0.0070, 0.0134] | **0.0221** | 0.0079 | 0.0220 | 0.0859 | -0.0007 [-0.0022, +0.0006] | 0.344 | -0.0009 [-0.0054, +0.0036] | 0.705 |
| d1_purendcg | 0.0322 | [0.0264, 0.0385] | **0.0538** | 0.0255 | 0.0615 | 0.1719 | +0.0215 [+0.0157, +0.0275] | 0.000 | +0.0213 [+0.0153, +0.0275] | 0.000 |

> The CI here is over the *pooled* per-row NDCG@10, not over the macro; the macro column is the mean of the per-intent means, as published.

### B4 — the per-intent column, filled in for the single-query arms too

The published Beauty table leaves every single-query arm's per-intent cell as `n/a`. There is nothing to compute differently: a single-query arm returns one ranked list, and that list is scored separately on each intent's test subset — exactly what the MIND table already does. Filled in below for every arm and every task.

| Arm | personalized | complementary | trending | brand_loyalty | MACRO |
|---|---|---|---|---|---|
| no-generation (concat-ctx) | 0.0157 | 0.0021 | 0.0050 | 0.0210 | 0.0109 |
| base per-intent | 0.0234 | 0.0048 | 0.0084 | 0.0507 | 0.0218 |
| base single-query | 0.0132 | 0.0132 | 0.0111 | 0.0532 | 0.0227 |
| trained single-query | 0.0104 | 0.0060 | 0.0060 | 0.0205 | 0.0107 |
| INTENT-Q | 0.0285 | 0.0300 | 0.0157 | 0.0777 | 0.0380 |
| b3_instr | 0.0111 | 0.0031 | 0.0049 | 0.0211 | 0.0100 |
| d1_purendcg | 0.0311 | 0.0224 | 0.0084 | 0.0669 | 0.0322 |

Same table at **NDCG@100**, where a full catalogue actually has resolution:

| Arm | personalized | complementary | trending | brand_loyalty | MACRO |
|---|---|---|---|---|---|
| no-generation (concat-ctx) | 0.0352 | 0.0059 | 0.0110 | 0.0494 | 0.0254 |
| base per-intent | 0.0487 | 0.0112 | 0.0217 | 0.0703 | 0.0380 |
| base single-query | 0.0325 | 0.0221 | 0.0220 | 0.0737 | 0.0376 |
| trained single-query | 0.0254 | 0.0120 | 0.0191 | 0.0337 | 0.0226 |
| INTENT-Q | 0.0528 | 0.0509 | 0.0275 | 0.1048 | 0.0590 |
| b3_instr | 0.0262 | 0.0081 | 0.0190 | 0.0352 | 0.0221 |
| d1_purendcg | 0.0618 | 0.0393 | 0.0210 | 0.0932 | 0.0538 |

## Table B — A1: no intent label is read anywhere

Every lane is generated for every sample, the m lists are fused, and the result is scored against the held-out purchase. The last row keeps the gold label for routing only — its targets are the same as every other row here, so it *is* comparable, unlike Table A.

| Arm | Fusion | NDCG@10 (MACRO) | **NDCG@100 (MACRO)** | Nat.-freq wtd (N@10) | Recall@10 | Recall@100 | MRR | HR@10 | Δ vs single-query (N@10) [95% CI] | p | Δ vs no-generation (concat-ctx) | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no-generation (concat-ctx) | — | 0.0109 | **0.0254** | 0.0085 | 0.0220 | 0.0962 | 0.0106 | 0.0220 | +0.0002 [-0.0045, +0.0049] | 0.930 | — | — |
| base per-intent | rrf60 | 0.0212 | **0.0410** | 0.0159 | 0.0415 | 0.1431 | 0.0189 | 0.0415 | +0.0104 [+0.0055, +0.0154] | 0.000 | +0.0102 | 0.000 |
| base per-intent | rrf10 | 0.0241 | **0.0417** | 0.0180 | 0.0483 | 0.1382 | 0.0204 | 0.0483 | +0.0134 [+0.0084, +0.0185] | 0.000 | +0.0132 | 0.000 |
| base per-intent | interleave | 0.0222 | **0.0397** | 0.0165 | 0.0435 | 0.1343 | 0.0193 | 0.0435 | +0.0115 [+0.0063, +0.0167] | 0.000 | +0.0113 | 0.000 |
| base per-intent | zmax | 0.0271 | **0.0423** | 0.0206 | 0.0503 | 0.1309 | 0.0229 | 0.0503 | +0.0164 [+0.0109, +0.0220] | 0.000 | +0.0161 | 0.000 |
| base per-intent | budget_split | 0.0201 | **0.0343** | 0.0148 | 0.0366 | 0.1094 | 0.0182 | 0.0366 | +0.0094 [+0.0040, +0.0149] | 0.000 | +0.0092 | 0.001 |
| base single-query | — | 0.0227 | **0.0376** | 0.0183 | 0.0439 | 0.1226 | 0.0190 | 0.0439 | +0.0119 [+0.0070, +0.0170] | 0.000 | +0.0117 | 0.000 |
| trained single-query | — | 0.0107 | **0.0226** | 0.0090 | 0.0215 | 0.0830 | 0.0101 | 0.0215 | — | — | -0.0002 | 0.930 |
| INTENT-Q | rrf60 | 0.0362 | **0.0596** | 0.0282 | 0.0679 | 0.1875 | 0.0314 | 0.0679 | +0.0254 [+0.0195, +0.0316] | 0.000 | +0.0252 | 0.000 |
| INTENT-Q | rrf10 | 0.0392 | **0.0629** | 0.0309 | 0.0742 | 0.1953 | 0.0334 | 0.0742 | +0.0285 [+0.0224, +0.0349] | 0.000 | +0.0283 | 0.000 |
| INTENT-Q | interleave | 0.0366 | **0.0610** | 0.0285 | 0.0723 | 0.1958 | 0.0309 | 0.0723 | +0.0259 [+0.0197, +0.0321] | 0.000 | +0.0256 | 0.000 |
| INTENT-Q | zmax | 0.0387 | **0.0625** | 0.0301 | 0.0757 | 0.1982 | 0.0322 | 0.0757 | +0.0280 [+0.0217, +0.0344] | 0.000 | +0.0278 | 0.000 |
| INTENT-Q | budget_split | 0.0321 | **0.0511** | 0.0248 | 0.0601 | 0.1592 | 0.0276 | 0.0601 | +0.0214 [+0.0153, +0.0275] | 0.000 | +0.0211 | 0.000 |
| b3_instr | rrf60 | 0.0095 | **0.0221** | 0.0077 | 0.0195 | 0.0854 | 0.0090 | 0.0195 | -0.0012 [-0.0023, -0.0002] | 0.018 | -0.0014 | 0.548 |
| b3_instr | rrf10 | 0.0098 | **0.0220** | 0.0080 | 0.0205 | 0.0845 | 0.0091 | 0.0205 | -0.0009 [-0.0018, -0.0000] | 0.042 | -0.0011 | 0.631 |
| b3_instr | interleave | 0.0095 | **0.0214** | 0.0077 | 0.0195 | 0.0806 | 0.0091 | 0.0195 | -0.0012 [-0.0025, -0.0001] | 0.037 | -0.0014 | 0.527 |
| b3_instr | zmax | 0.0107 | **0.0220** | 0.0086 | 0.0225 | 0.0820 | 0.0095 | 0.0225 | -0.0000 [-0.0014, +0.0013] | 0.987 | -0.0002 | 0.923 |
| b3_instr | budget_split | 0.0114 | **0.0235** | 0.0097 | 0.0249 | 0.0889 | 0.0098 | 0.0249 | +0.0007 [-0.0004, +0.0018] | 0.200 | +0.0005 | 0.832 |
| g4_decompose | rrf60 | 0.0185 | **0.0432** | 0.0136 | 0.0396 | 0.1646 | 0.0174 | 0.0396 | +0.0078 [+0.0029, +0.0129] | 0.001 | +0.0075 | 0.002 |
| g4_decompose | rrf10 | 0.0215 | **0.0443** | 0.0159 | 0.0483 | 0.1626 | 0.0184 | 0.0483 | +0.0108 [+0.0058, +0.0159] | 0.000 | +0.0106 | 0.000 |
| g4_decompose | interleave | 0.0202 | **0.0430** | 0.0155 | 0.0464 | 0.1597 | 0.0175 | 0.0464 | +0.0094 [+0.0046, +0.0143] | 0.000 | +0.0092 | 0.000 |
| g4_decompose | zmax | 0.0243 | **0.0471** | 0.0186 | 0.0547 | 0.1699 | 0.0198 | 0.0547 | +0.0136 [+0.0083, +0.0190] | 0.000 | +0.0134 | 0.000 |
| g4_decompose | budget_split | 0.0185 | **0.0310** | 0.0142 | 0.0366 | 0.0991 | 0.0160 | 0.0366 | +0.0078 [+0.0026, +0.0131] | 0.002 | +0.0075 | 0.002 |
| b2_t10_s0 | rrf60 | 0.0087 | **0.0218** | 0.0076 | 0.0186 | 0.0859 | 0.0087 | 0.0186 | -0.0020 [-0.0047, +0.0007] | 0.156 | -0.0022 | 0.339 |
| b2_t10_s0 | rrf10 | 0.0102 | **0.0231** | 0.0085 | 0.0210 | 0.0884 | 0.0097 | 0.0210 | -0.0005 [-0.0035, +0.0023] | 0.702 | -0.0008 | 0.735 |
| b2_t10_s0 | interleave | 0.0110 | **0.0246** | 0.0093 | 0.0215 | 0.0928 | 0.0106 | 0.0215 | +0.0002 [-0.0029, +0.0036] | 0.895 | +0.0000 | 0.995 |
| b2_t10_s0 | zmax | 0.0126 | **0.0262** | 0.0101 | 0.0229 | 0.0942 | 0.0123 | 0.0229 | +0.0019 [-0.0014, +0.0053] | 0.279 | +0.0016 | 0.524 |
| b2_t10_s0 | budget_split | 0.0114 | **0.0228** | 0.0099 | 0.0220 | 0.0825 | 0.0105 | 0.0220 | +0.0006 [-0.0027, +0.0041] | 0.720 | +0.0004 | 0.864 |
| b2_t10_s1 | rrf60 | 0.0089 | **0.0219** | 0.0077 | 0.0210 | 0.0884 | 0.0081 | 0.0210 | -0.0019 [-0.0047, +0.0008] | 0.183 | -0.0021 | 0.353 |
| b2_t10_s1 | rrf10 | 0.0087 | **0.0226** | 0.0076 | 0.0200 | 0.0908 | 0.0083 | 0.0200 | -0.0020 [-0.0048, +0.0007] | 0.153 | -0.0022 | 0.316 |
| b2_t10_s1 | interleave | 0.0101 | **0.0239** | 0.0080 | 0.0215 | 0.0918 | 0.0098 | 0.0215 | -0.0006 [-0.0039, +0.0028] | 0.735 | -0.0008 | 0.731 |
| b2_t10_s1 | zmax | 0.0128 | **0.0265** | 0.0100 | 0.0239 | 0.0938 | 0.0124 | 0.0239 | +0.0021 [-0.0012, +0.0056] | 0.226 | +0.0019 | 0.449 |
| b2_t10_s1 | budget_split | 0.0085 | **0.0206** | 0.0073 | 0.0176 | 0.0801 | 0.0085 | 0.0176 | -0.0022 [-0.0055, +0.0012] | 0.205 | -0.0024 | 0.295 |
| b2_t10_s2 | rrf60 | 0.0089 | **0.0224** | 0.0075 | 0.0186 | 0.0884 | 0.0089 | 0.0186 | -0.0018 [-0.0047, +0.0010] | 0.200 | -0.0021 | 0.366 |
| b2_t10_s2 | rrf10 | 0.0098 | **0.0240** | 0.0081 | 0.0190 | 0.0923 | 0.0100 | 0.0190 | -0.0009 [-0.0039, +0.0021] | 0.551 | -0.0011 | 0.634 |
| b2_t10_s2 | interleave | 0.0105 | **0.0243** | 0.0088 | 0.0225 | 0.0938 | 0.0099 | 0.0225 | -0.0002 [-0.0034, +0.0031] | 0.907 | -0.0004 | 0.866 |
| b2_t10_s2 | zmax | 0.0127 | **0.0260** | 0.0102 | 0.0259 | 0.0952 | 0.0116 | 0.0259 | +0.0020 [-0.0012, +0.0052] | 0.224 | +0.0017 | 0.486 |
| b2_t10_s2 | budget_split | 0.0067 | **0.0191** | 0.0059 | 0.0137 | 0.0767 | 0.0075 | 0.0137 | -0.0040 [-0.0074, -0.0007] | 0.018 | -0.0042 | 0.055 |
| d1_purendcg | rrf60 | 0.0347 | **0.0568** | 0.0268 | 0.0698 | 0.1855 | 0.0284 | 0.0698 | +0.0240 [+0.0181, +0.0299] | 0.000 | +0.0237 | 0.000 |
| d1_purendcg | rrf10 | 0.0354 | **0.0596** | 0.0271 | 0.0698 | 0.1929 | 0.0299 | 0.0698 | +0.0247 [+0.0188, +0.0307] | 0.000 | +0.0244 | 0.000 |
| d1_purendcg | interleave | 0.0331 | **0.0580** | 0.0259 | 0.0679 | 0.1929 | 0.0279 | 0.0679 | +0.0224 [+0.0167, +0.0282] | 0.000 | +0.0222 | 0.000 |
| d1_purendcg | zmax | 0.0363 | **0.0598** | 0.0282 | 0.0737 | 0.1934 | 0.0298 | 0.0737 | +0.0256 [+0.0197, +0.0317] | 0.000 | +0.0254 | 0.000 |
| d1_purendcg | budget_split | 0.0312 | **0.0499** | 0.0248 | 0.0610 | 0.1572 | 0.0262 | 0.0610 | +0.0205 [+0.0148, +0.0263] | 0.000 | +0.0202 | 0.000 |
| INTENT-Q + ORACLE routing | oracle-route | 0.0380 | **0.0590** | 0.0315 | 0.0693 | 0.1792 | 0.0325 | 0.0693 | +0.0273 [+0.0206, +0.0340] | 0.000 | +0.0270 | 0.000 |

## How much of the published number comes from the oracle

| | NDCG@10 (MACRO) |
|---|---|
| INTENT-Q + best fusion (`rrf10`), no labels | 0.0392 |
| INTENT-Q + ORACLE routing, same targets | 0.0380 |
| **routing-oracle gap** | **-0.0012** |
| INTENT-Q, published protocol (routing + gold targets) | 0.0380 |

Routing-oracle gap, paired: **-0.0012** [-0.0050, +0.0025], p=0.517 on NDCG@10; **-0.0040** [-0.0077, -0.0002], p=0.039 on NDCG@100.

| | NDCG@10 | NDCG@100 |
|---|---|---|
| INTENT-Q + best fusion (`rrf10`) | 0.0392 | 0.0629 |
| INTENT-Q + ORACLE routing | 0.0380 | 0.0590 |
| INTENT-Q, published protocol | 0.0380 | 0.0590 |

Beauty has one target per sample, so the gold label narrows nothing and the published number and the routing-oracle row are the *same* measurement. The whole oracle content of the published MACRO is therefore the routing gap above.

INTENT-Q + `rrf10` vs trained single-query, no labels either side: **+0.0285** [+0.0224, +0.0349], p=0.000, 136 up / 26 down / 1886 tied of 2048.

INTENT-Q + `rrf10` vs the no-generation floor: **+0.0283** [+0.0217, +0.0351], p=0.000, 142 up / 29 down / 1877 tied.

## Which lane supplies the best hit (diagnostic)

`# ORACLE — diagnostic only`: the *rows* are grouped by gold intent. The fusion itself never saw a label.

| gold intent | personalized | complementary | trending | brand_loyalty | none |
|---|---|---|---|---|---|
| personalized | 15.2% | 11.9% | 14.8% | 18.4% | 39.6% |
| complementary | 6.2% | 23.2% | 7.8% | 13.5% | 49.2% |
| trending | 7.2% | 7.2% | 13.5% | 9.6% | 62.5% |
| brand_loyalty | 14.1% | 20.1% | 9.0% | 20.3% | 36.5% |

