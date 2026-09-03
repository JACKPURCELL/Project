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

Same table at **NDCG@100**, where a full catalogue actually has resolution:

| Arm | personalized | exploratory | trending | zeitgeist | MACRO |
|---|---|---|---|---|---|
| no-generation (concat-ctx) | 0.4648 | 0.4041 | 0.5101 | 0.4240 | 0.4508 |
| base per-intent | 0.5008 | 0.4404 | 0.5310 | 0.4712 | 0.4858 |
| base single-query | 0.4683 | 0.4185 | 0.5036 | 0.4581 | 0.4621 |
| trained single-query | 0.5062 | 0.4164 | 0.5301 | 0.4733 | 0.4815 |
| INTENT-Q | 0.4907 | 0.4899 | 0.5483 | 0.5166 | 0.5114 |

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
| base per-intent | advance | 0.4089 | **0.5035** | 0.4089 | 0.6351 | 0.9862 | 0.3797 | 0.7510 | +0.0005 [-0.0101, +0.0113] | 0.937 | +0.0250 | 0.001 |
| base single-query | — | 0.3823 | **0.4865** | 0.3823 | 0.5916 | 0.9805 | 0.3611 | 0.6929 | -0.0261 [-0.0365, -0.0157] | 0.000 | -0.0016 | 0.813 |
| trained single-query | — | 0.4084 | **0.5074** | 0.4084 | 0.6173 | 0.9846 | 0.3917 | 0.7271 | — | — | +0.0245 | 0.000 |
| INTENT-Q | rrf60 | 0.4051 | **0.5037** | 0.4051 | 0.6259 | 0.9877 | 0.3798 | 0.7363 | -0.0033 [-0.0145, +0.0073] | 0.533 | +0.0212 | 0.000 |
| INTENT-Q | rrf10 | 0.4138 | **0.5108** | 0.4138 | 0.6337 | 0.9871 | 0.3897 | 0.7476 | +0.0054 [-0.0053, +0.0158] | 0.323 | +0.0299 | 0.000 |
| INTENT-Q | interleave | 0.4250 | **0.5181** | 0.4250 | 0.6453 | 0.9861 | 0.3982 | 0.7578 | +0.0166 [+0.0050, +0.0281] | 0.006 | +0.0411 | 0.000 |
| INTENT-Q | zmax | 0.4428 | **0.5348** | 0.4428 | 0.6511 | 0.9869 | 0.4268 | 0.7617 | +0.0343 [+0.0228, +0.0457] | 0.000 | +0.0588 | 0.000 |
| INTENT-Q | budget_split | 0.4018 | **0.5006** | 0.4018 | 0.6213 | 0.9858 | 0.3755 | 0.7393 | -0.0066 [-0.0194, +0.0058] | 0.299 | +0.0179 | 0.006 |
| INTENT-Q | advance | 0.4240 | **0.5148** | 0.4240 | 0.6529 | 0.9866 | 0.3924 | 0.7681 | +0.0156 [+0.0037, +0.0271] | 0.009 | +0.0401 | 0.000 |
| mqrl | rrf60 | 0.3860 | **0.4867** | 0.3860 | 0.6182 | 0.9880 | 0.3552 | 0.7314 | -0.0225 [-0.0344, -0.0108] | 0.000 | +0.0021 | 0.718 |
| mqrl | rrf10 | 0.3976 | **0.4940** | 0.3976 | 0.6342 | 0.9874 | 0.3663 | 0.7524 | -0.0108 [-0.0227, +0.0003] | 0.057 | +0.0137 | 0.016 |
| mqrl | interleave | 0.4384 | **0.5307** | 0.4384 | 0.6485 | 0.9862 | 0.4209 | 0.7729 | +0.0300 [+0.0189, +0.0410] | 0.000 | +0.0545 | 0.000 |
| mqrl | zmax | 0.4214 | **0.5128** | 0.4214 | 0.6518 | 0.9866 | 0.3965 | 0.7729 | +0.0130 [+0.0011, +0.0247] | 0.034 | +0.0375 | 0.000 |
| mqrl | budget_split | 0.4183 | **0.5160** | 0.4183 | 0.6214 | 0.9864 | 0.4024 | 0.7324 | +0.0099 [-0.0015, +0.0211] | 0.089 | +0.0344 | 0.000 |
| mqrl | advance | 0.4387 | **0.5305** | 0.4387 | 0.6510 | 0.9871 | 0.4202 | 0.7729 | +0.0303 [+0.0192, +0.0412] | 0.000 | +0.0548 | 0.000 |
| mqrl_t08 | rrf60 | 0.3889 | **0.4865** | 0.3889 | 0.6283 | 0.9868 | 0.3519 | 0.7432 | -0.0195 [-0.0313, -0.0081] | 0.001 | +0.0050 | 0.384 |
| mqrl_t08 | rrf10 | 0.3939 | **0.4901** | 0.3939 | 0.6346 | 0.9874 | 0.3581 | 0.7485 | -0.0145 [-0.0258, -0.0033] | 0.010 | +0.0100 | 0.076 |
| mqrl_t08 | interleave | 0.4324 | **0.5257** | 0.4324 | 0.6443 | 0.9864 | 0.4108 | 0.7593 | +0.0240 [+0.0129, +0.0350] | 0.000 | +0.0485 | 0.000 |
| mqrl_t08 | zmax | 0.4115 | **0.5052** | 0.4115 | 0.6435 | 0.9868 | 0.3810 | 0.7563 | +0.0031 [-0.0091, +0.0150] | 0.625 | +0.0276 | 0.000 |
| mqrl_t08 | budget_split | 0.4156 | **0.5130** | 0.4156 | 0.6240 | 0.9862 | 0.3930 | 0.7300 | +0.0072 [-0.0041, +0.0184] | 0.222 | +0.0317 | 0.000 |
| mqrl_t08 | advance | 0.4318 | **0.5248** | 0.4318 | 0.6440 | 0.9860 | 0.4100 | 0.7598 | +0.0234 [+0.0124, +0.0343] | 0.000 | +0.0479 | 0.000 |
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

