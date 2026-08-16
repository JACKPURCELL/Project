# A1 / A2 / A3 — mind

- 2048 (sample, gold-intent) rows: the published protocol's own sample, reproduced from `np.random.default_rng(42)`.
- 95% CIs and p values: paired bootstrap over rows, 10,000 resamples. Greedy decoding throughout.

## Table A — the published protocol (ORACLE routing + gold target subset)

This is the paper's own table, with the second averaging convention (A2) and CIs (A3) added. Every row reads the ground-truth intent label twice: to pick which lane to score, and to decide which positives count.

| Arm | NDCG@10 (MACRO) | 95% CI | **NDCG@100 (MACRO)** | Nat.-freq wtd (N@10) | Recall@10 | Recall@100 | Δ vs single-query (N@10) | p | Δ vs no-generation (concat-ctx) | p |
|---|---|---|---|---|---|---|---|---|---|---|
| no-generation (concat-ctx) | 0.3658 | [0.3512, 0.3804] | **0.4508** | 0.3658 | 0.6144 | 0.9886 | -0.0342 [-0.0482, -0.0208] | 0.000 | — | — |
| base per-intent | 0.4065 | [0.3908, 0.4223] | **0.4858** | 0.4065 | 0.6379 | 0.9841 | +0.0065 [-0.0069, +0.0198] | 0.339 | +0.0407 [+0.0263, +0.0555] | 0.000 |
| base single-query | 0.3755 | [0.3597, 0.3915] | **0.4621** | 0.3755 | 0.6018 | 0.9838 | -0.0245 [-0.0358, -0.0134] | 0.000 | +0.0097 [-0.0045, +0.0240] | 0.183 |
| trained single-query | 0.4000 | [0.3843, 0.4158] | **0.4815** | 0.4000 | 0.6313 | 0.9878 | — | — | +0.0342 [+0.0208, +0.0482] | 0.000 |
| INTENT-Q | 0.4379 | [0.4220, 0.4539] | **0.5114** | 0.4379 | 0.6691 | 0.9879 | +0.0379 [+0.0243, +0.0513] | 0.000 | +0.0721 [+0.0571, +0.0873] | 0.000 |
| b3_instr | 0.4043 | [0.3886, 0.4199] | **0.4834** | 0.4043 | 0.6418 | 0.9877 | +0.0043 [-0.0004, +0.0092] | 0.072 | +0.0385 [+0.0249, +0.0528] | 0.000 |

> The CI here is over the *pooled* per-row NDCG@10, not over the macro; the macro column is the mean of the per-intent means, as published.

### B4 — the per-intent column, filled in for the single-query arms too

The published Beauty table leaves every single-query arm's per-intent cell as `n/a`. There is nothing to compute differently: a single-query arm returns one ranked list, and that list is scored separately on each intent's test subset — exactly what the MIND table already does. Filled in below for every arm and every task.

| Arm | personalized | exploratory | trending | zeitgeist | MACRO |
|---|---|---|---|---|---|
| no-generation (concat-ctx) | 0.3804 | 0.3034 | 0.4406 | 0.3389 | 0.3658 |
| base per-intent | 0.4189 | 0.3501 | 0.4603 | 0.3969 | 0.4065 |
| base single-query | 0.3765 | 0.3188 | 0.4334 | 0.3732 | 0.3755 |
| trained single-query | 0.4270 | 0.3136 | 0.4643 | 0.3951 | 0.4000 |
| INTENT-Q | 0.4063 | 0.4126 | 0.4822 | 0.4507 | 0.4379 |
| b3_instr | 0.4278 | 0.3177 | 0.4665 | 0.4053 | 0.4043 |

Same table at **NDCG@100**, where a full catalogue actually has resolution:

| Arm | personalized | exploratory | trending | zeitgeist | MACRO |
|---|---|---|---|---|---|
| no-generation (concat-ctx) | 0.4648 | 0.4041 | 0.5101 | 0.4240 | 0.4508 |
| base per-intent | 0.5008 | 0.4404 | 0.5310 | 0.4712 | 0.4858 |
| base single-query | 0.4683 | 0.4185 | 0.5036 | 0.4581 | 0.4621 |
| trained single-query | 0.5062 | 0.4164 | 0.5301 | 0.4733 | 0.4815 |
| INTENT-Q | 0.4907 | 0.4899 | 0.5483 | 0.5166 | 0.5114 |
| b3_instr | 0.5101 | 0.4133 | 0.5312 | 0.4790 | 0.4834 |

## Table B — A1: no intent label is read anywhere

Every lane is generated for every sample, the m lists are fused, and the result is scored against every article actually clicked in the impression. The last row keeps the gold label for routing only — its targets are the same as every other row here, so it *is* comparable, unlike Table A.

| Arm | Fusion | NDCG@10 (MACRO) | **NDCG@100 (MACRO)** | Nat.-freq wtd (N@10) | Recall@10 | Recall@100 | MRR | HR@10 | Δ vs single-query (N@10) [95% CI] | p | Δ vs no-generation (concat-ctx) | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no-generation (concat-ctx) | — | 0.3839 | **0.4859** | 0.3839 | 0.6084 | 0.9885 | 0.3575 | 0.7236 | -0.0245 [-0.0374, -0.0120] | 0.000 | — | — |
| base per-intent | rrf60 | 0.3919 | **0.4906** | 0.3919 | 0.6204 | 0.9856 | 0.3621 | 0.7334 | -0.0165 [-0.0270, -0.0060] | 0.002 | +0.0080 | 0.180 |
| base per-intent | rrf10 | 0.3950 | **0.4951** | 0.3950 | 0.6181 | 0.9857 | 0.3687 | 0.7285 | -0.0134 [-0.0240, -0.0030] | 0.010 | +0.0111 | 0.067 |
| base per-intent | interleave | 0.4096 | **0.5042** | 0.4096 | 0.6357 | 0.9865 | 0.3813 | 0.7476 | +0.0012 [-0.0095, +0.0120] | 0.834 | +0.0257 | 0.000 |
| base per-intent | zmax | 0.4190 | **0.5136** | 0.4190 | 0.6369 | 0.9866 | 0.3963 | 0.7500 | +0.0105 [-0.0004, +0.0215] | 0.059 | +0.0350 | 0.000 |
| base per-intent | budget_split | 0.3857 | **0.4886** | 0.3857 | 0.6023 | 0.9845 | 0.3606 | 0.7129 | -0.0227 [-0.0345, -0.0105] | 0.000 | +0.0018 | 0.794 |
| base single-query | — | 0.3823 | **0.4865** | 0.3823 | 0.5916 | 0.9805 | 0.3611 | 0.6929 | -0.0261 [-0.0365, -0.0157] | 0.000 | -0.0016 | 0.813 |
| trained single-query | — | 0.4084 | **0.5074** | 0.4084 | 0.6173 | 0.9846 | 0.3917 | 0.7271 | — | — | +0.0245 | 0.000 |
| INTENT-Q | rrf60 | 0.4051 | **0.5037** | 0.4051 | 0.6259 | 0.9877 | 0.3798 | 0.7363 | -0.0033 [-0.0145, +0.0073] | 0.533 | +0.0212 | 0.000 |
| INTENT-Q | rrf10 | 0.4138 | **0.5108** | 0.4138 | 0.6337 | 0.9871 | 0.3897 | 0.7476 | +0.0054 [-0.0053, +0.0158] | 0.323 | +0.0299 | 0.000 |
| INTENT-Q | interleave | 0.4250 | **0.5181** | 0.4250 | 0.6453 | 0.9861 | 0.3982 | 0.7578 | +0.0166 [+0.0050, +0.0281] | 0.006 | +0.0411 | 0.000 |
| INTENT-Q | zmax | 0.4428 | **0.5348** | 0.4428 | 0.6511 | 0.9869 | 0.4268 | 0.7617 | +0.0343 [+0.0228, +0.0457] | 0.000 | +0.0588 | 0.000 |
| INTENT-Q | budget_split | 0.4018 | **0.5006** | 0.4018 | 0.6213 | 0.9858 | 0.3755 | 0.7393 | -0.0066 [-0.0194, +0.0058] | 0.299 | +0.0179 | 0.006 |
| b3_instr | rrf60 | 0.4070 | **0.5059** | 0.4070 | 0.6177 | 0.9835 | 0.3908 | 0.7241 | -0.0014 [-0.0050, +0.0021] | 0.419 | +0.0231 | 0.000 |
| b3_instr | rrf10 | 0.4083 | **0.5069** | 0.4083 | 0.6185 | 0.9835 | 0.3923 | 0.7266 | -0.0001 [-0.0035, +0.0033] | 0.962 | +0.0244 | 0.000 |
| b3_instr | interleave | 0.4023 | **0.5013** | 0.4023 | 0.6153 | 0.9813 | 0.3841 | 0.7207 | -0.0061 [-0.0113, -0.0009] | 0.018 | +0.0184 | 0.004 |
| b3_instr | zmax | 0.4052 | **0.5029** | 0.4052 | 0.6198 | 0.9821 | 0.3876 | 0.7285 | -0.0032 [-0.0074, +0.0009] | 0.129 | +0.0213 | 0.001 |
| b3_instr | budget_split | 0.3945 | **0.4954** | 0.3945 | 0.6046 | 0.9803 | 0.3780 | 0.7114 | -0.0139 [-0.0204, -0.0074] | 0.000 | +0.0106 | 0.128 |
| g4_decompose | rrf60 | 0.3666 | **0.4716** | 0.3666 | 0.5976 | 0.9873 | 0.3349 | 0.7114 | -0.0418 [-0.0543, -0.0295] | 0.000 | -0.0173 | 0.002 |
| g4_decompose | rrf10 | 0.3719 | **0.4737** | 0.3719 | 0.6108 | 0.9872 | 0.3373 | 0.7231 | -0.0365 [-0.0489, -0.0242] | 0.000 | -0.0120 | 0.031 |
| g4_decompose | interleave | 0.3978 | **0.4962** | 0.3978 | 0.6229 | 0.9865 | 0.3693 | 0.7363 | -0.0106 [-0.0230, +0.0016] | 0.087 | +0.0139 | 0.033 |
| g4_decompose | zmax | 0.3905 | **0.4891** | 0.3905 | 0.6218 | 0.9865 | 0.3559 | 0.7378 | -0.0180 [-0.0314, -0.0047] | 0.005 | +0.0066 | 0.318 |
| g4_decompose | budget_split | 0.3808 | **0.4840** | 0.3808 | 0.5982 | 0.9822 | 0.3540 | 0.7021 | -0.0276 [-0.0405, -0.0153] | 0.000 | -0.0031 | 0.636 |
| b2_t10_s0 | rrf60 | 0.4263 | **0.5205** | 0.4263 | 0.6382 | 0.9870 | 0.4095 | 0.7549 | +0.0179 [+0.0118, +0.0242] | 0.000 | +0.0424 | 0.000 |
| b2_t10_s0 | rrf10 | 0.4283 | **0.5227** | 0.4283 | 0.6381 | 0.9870 | 0.4129 | 0.7534 | +0.0199 [+0.0136, +0.0262] | 0.000 | +0.0444 | 0.000 |
| b2_t10_s0 | interleave | 0.4320 | **0.5258** | 0.4320 | 0.6402 | 0.9871 | 0.4162 | 0.7573 | +0.0236 [+0.0166, +0.0306] | 0.000 | +0.0481 | 0.000 |
| b2_t10_s0 | zmax | 0.4322 | **0.5256** | 0.4322 | 0.6422 | 0.9868 | 0.4174 | 0.7588 | +0.0238 [+0.0171, +0.0307] | 0.000 | +0.0483 | 0.000 |
| b2_t10_s0 | budget_split | 0.4253 | **0.5209** | 0.4253 | 0.6331 | 0.9878 | 0.4116 | 0.7476 | +0.0168 [+0.0099, +0.0241] | 0.000 | +0.0414 | 0.000 |
| b2_t10_s1 | rrf60 | 0.4244 | **0.5196** | 0.4244 | 0.6340 | 0.9867 | 0.4086 | 0.7495 | +0.0159 [+0.0100, +0.0219] | 0.000 | +0.0405 | 0.000 |
| b2_t10_s1 | rrf10 | 0.4259 | **0.5212** | 0.4259 | 0.6344 | 0.9868 | 0.4109 | 0.7490 | +0.0174 [+0.0114, +0.0235] | 0.000 | +0.0419 | 0.000 |
| b2_t10_s1 | interleave | 0.4289 | **0.5232** | 0.4289 | 0.6401 | 0.9875 | 0.4140 | 0.7539 | +0.0205 [+0.0141, +0.0270] | 0.000 | +0.0450 | 0.000 |
| b2_t10_s1 | zmax | 0.4287 | **0.5236** | 0.4287 | 0.6384 | 0.9877 | 0.4140 | 0.7534 | +0.0203 [+0.0141, +0.0268] | 0.000 | +0.0448 | 0.000 |
| b2_t10_s1 | budget_split | 0.4243 | **0.5194** | 0.4243 | 0.6328 | 0.9863 | 0.4095 | 0.7412 | +0.0159 [+0.0092, +0.0227] | 0.000 | +0.0404 | 0.000 |
| b2_t10_s2 | rrf60 | 0.4204 | **0.5161** | 0.4204 | 0.6323 | 0.9868 | 0.4022 | 0.7456 | +0.0120 [+0.0058, +0.0183] | 0.000 | +0.0365 | 0.000 |
| b2_t10_s2 | rrf10 | 0.4233 | **0.5188** | 0.4233 | 0.6336 | 0.9868 | 0.4062 | 0.7476 | +0.0149 [+0.0088, +0.0211] | 0.000 | +0.0394 | 0.000 |
| b2_t10_s2 | interleave | 0.4297 | **0.5244** | 0.4297 | 0.6368 | 0.9870 | 0.4149 | 0.7495 | +0.0213 [+0.0148, +0.0278] | 0.000 | +0.0458 | 0.000 |
| b2_t10_s2 | zmax | 0.4304 | **0.5247** | 0.4304 | 0.6375 | 0.9872 | 0.4164 | 0.7515 | +0.0219 [+0.0154, +0.0286] | 0.000 | +0.0465 | 0.000 |
| b2_t10_s2 | budget_split | 0.4253 | **0.5200** | 0.4253 | 0.6344 | 0.9863 | 0.4094 | 0.7466 | +0.0168 [+0.0102, +0.0237] | 0.000 | +0.0414 | 0.000 |
| INTENT-Q + ORACLE routing | oracle-route | 0.4342 | **0.5284** | 0.4342 | 0.6408 | 0.9860 | 0.4144 | 0.7529 | +0.0257 [+0.0132, +0.0380] | 0.000 | +0.0503 | 0.000 |

## How much of the published number comes from the oracle

| | NDCG@10 (MACRO) |
|---|---|
| INTENT-Q + best fusion (`zmax`), no labels | 0.4428 |
| INTENT-Q + ORACLE routing, same targets | 0.4342 |
| **routing-oracle gap** | **-0.0086** |
| INTENT-Q, published protocol (routing + gold targets) | 0.4379 |

Routing-oracle gap, paired: **-0.0086** [-0.0190, +0.0018], p=0.105 on NDCG@10; **-0.0064** [-0.0154, +0.0025], p=0.163 on NDCG@100.

| | NDCG@10 | NDCG@100 |
|---|---|---|
| INTENT-Q + best fusion (`zmax`) | 0.4428 | 0.5348 |
| INTENT-Q + ORACLE routing | 0.4342 | 0.5284 |
| INTENT-Q, published protocol | 0.4379 | 0.5114 |

> **Not a subtraction.** On this task the gold label also picks *which positives count*, so the published number is computed against a different (smaller) target set and is not on the same scale as the rows above. Only the routing gap is a like-for-like difference; the published column is reported beside it, not subtracted from it.

INTENT-Q + `zmax` vs trained single-query, no labels either side: **+0.0343** [+0.0228, +0.0457], p=0.000, 685 up / 610 down / 753 tied of 2048.

INTENT-Q + `zmax` vs the no-generation floor: **+0.0588** [+0.0453, +0.0731], p=0.000, 865 up / 611 down / 572 tied.

## Which lane supplies the best hit (diagnostic)

`# ORACLE — diagnostic only`: the *rows* are grouped by gold intent. The fusion itself never saw a label.

| gold intent | personalized | exploratory | trending | zeitgeist | none |
|---|---|---|---|---|---|
| personalized | 21.7% | 38.9% | 23.2% | 16.2% | 0.0% |
| exploratory | 22.5% | 45.5% | 21.5% | 10.5% | 0.0% |
| trending | 20.3% | 39.8% | 27.0% | 12.9% | 0.0% |
| zeitgeist | 21.5% | 32.4% | 31.6% | 14.5% | 0.0% |

