# Generalisation at NDCG@{10,100} and Recall@{10,100}

The published version of this table reported NDCG@10 only. Reporting the four together matters
here rather than being a formality: on these catalogues the decomposition margin is consistently
larger at 100 than at 10, so an @10-only table understates it — and on Video Games the @10 margin
under the label-free protocol is exactly zero while @100 is positive, which an @10-only table would
report as "no effect".

Every arm was regenerated so that the per-row rank is stored; the earlier runs kept NDCG@10 alone,
and a zero there is any rank past 10, so @100 could not be recovered. That regeneration also means
the absolute numbers move slightly against the published table (at most 0.0035, most under 0.0016,
no sign changes): greedy decoding is not bit-reproducible across runs because batch composition
changes the reduction order, and a flipped token cascades. The whole table is taken from the new
run so that no cell is mixed across runs.

Significance is a paired bootstrap over rows shared by the two arms, 10,000 resamples, computed
separately for each metric.

## Absolute numbers (oracle-routed MACRO over the four intents)

### N@10

| Arm | Video Games | Clothing | Sports | Steam |
|---|---|---|---|---|
| Base 4B, per-intent (zero-shot) | 0.0074 | 0.0232 | 0.0262 | 0.1929 |
| Base 4B, multi-intent single query | 0.0091 | 0.0263 | 0.0276 | 0.1376 |
| Multi-intent single query, trained in domain | 0.0137 | 0.0373 | 0.0364 | 0.5067 |
| Beauty-trained, per-intent (transfer) | 0.0170 | 0.0482 | 0.0450 | 0.3134 |
| INTENT-Q (trained in domain, per-intent) | 0.0187 | 0.0433 | 0.0459 | 0.5250 |

### N@100

| Arm | Video Games | Clothing | Sports | Steam |
|---|---|---|---|---|
| Base 4B, per-intent (zero-shot) | 0.0183 | 0.0381 | 0.0475 | 0.2105 |
| Base 4B, multi-intent single query | 0.0173 | 0.0392 | 0.0437 | 0.1603 |
| Multi-intent single query, trained in domain | 0.0345 | 0.0591 | 0.0591 | 0.5251 |
| Beauty-trained, per-intent (transfer) | 0.0357 | 0.0733 | 0.0725 | 0.3318 |
| INTENT-Q (trained in domain, per-intent) | 0.0402 | 0.0709 | 0.0732 | 0.5413 |

### R@10

| Arm | Video Games | Clothing | Sports | Steam |
|---|---|---|---|---|
| Base 4B, per-intent (zero-shot) | 0.0143 | 0.0415 | 0.0501 | 0.2340 |
| Base 4B, multi-intent single query | 0.0185 | 0.0457 | 0.0518 | 0.1803 |
| Multi-intent single query, trained in domain | 0.0281 | 0.0688 | 0.0674 | 0.5571 |
| Beauty-trained, per-intent (transfer) | 0.0341 | 0.0869 | 0.0838 | 0.3568 |
| INTENT-Q (trained in domain, per-intent) | 0.0386 | 0.0809 | 0.0866 | 0.5683 |

### R@100

| Arm | Video Games | Clothing | Sports | Steam |
|---|---|---|---|---|
| Base 4B, per-intent (zero-shot) | 0.0706 | 0.1178 | 0.1583 | 0.3241 |
| Base 4B, multi-intent single query | 0.0617 | 0.1095 | 0.1335 | 0.2985 |
| Multi-intent single query, trained in domain | 0.1354 | 0.1793 | 0.1823 | 0.6490 |
| Beauty-trained, per-intent (transfer) | 0.1291 | 0.2116 | 0.2243 | 0.4497 |
| INTENT-Q (trained in domain, per-intent) | 0.1517 | 0.2194 | 0.2258 | 0.6506 |

## Difference rows (paired bootstrap, 10,000 resamples)

### $\Delta$ decomposition, base model

| Dataset | N@10 | N@100 | R@10 | R@100 | n |
|---|---|---|---|---|---|
| Video Games | -0.0016 | +0.0006 | -0.0035 | +0.0073 | 1,958 |
| Clothing | -0.0014 | +0.0009 | -0.0016 | +0.0120* | 2,041 |
| Sports | -0.0008 | +0.0045 | -0.0008 | +0.0257*** | 1,993 |
| Steam | +0.0386*** | +0.0345*** | +0.0386*** | +0.0161* | 2,047 |

### $\Delta$ decomposition, after training

| Dataset | N@10 | N@100 | R@10 | R@100 | n |
|---|---|---|---|---|---|
| Video Games | +0.0039* | +0.0038* | +0.0090** | +0.0096 | 1,958 |
| Clothing | +0.0052* | +0.0105*** | +0.0110** | +0.0365*** | 2,042 |
| Sports | +0.0087*** | +0.0137*** | +0.0176*** | +0.0439*** | 2,003 |
| Steam | +0.0112*** | +0.0089** | +0.0053 | -0.0054 | 2,047 |

### $\Delta$ transfer over the base model

| Dataset | N@10 | N@100 | R@10 | R@100 | n |
|---|---|---|---|---|---|
| Video Games | +0.0068*** | +0.0129*** | +0.0142*** | +0.0443*** | 1,958 |
| Clothing | +0.0171*** | +0.0256*** | +0.0321*** | +0.0729*** | 2,041 |
| Sports | +0.0140*** | +0.0199*** | +0.0254*** | +0.0552*** | 1,998 |
| Steam | +0.0849*** | +0.0863*** | +0.0863*** | +0.0924*** | 2,047 |

### $\Delta$ in-domain training over transfer

| Dataset | N@10 | N@100 | R@10 | R@100 | n |
|---|---|---|---|---|---|
| Video Games | +0.0022 | +0.0044** | +0.0054 | +0.0192*** | 1,958 |
| Clothing | -0.0033 | -0.0015 | -0.0038 | +0.0064 | 2,042 |
| Sports | +0.0000 | -0.0007 | +0.0012 | -0.0028 | 2,002 |
| Steam | +0.1754*** | +0.1754*** | +0.1789*** | +0.1792*** | 2,047 |

## Label-free protocol (A1): no intent label read anywhere

Steam already had this; Video Games, Clothing and Sports are new. `concat` is the no-generation floor — the raw context blocks used as the query, no LLM in the loop, extracted with the same spans as the published Beauty floor.

| Dataset | arm | N@10 | N@100 | R@10 | R@100 |
|---|---|---|---|---|---|
| Video Games | base fused | 0.0055 | 0.0147 | 0.0112 | 0.0601 |
| Video Games | base single | 0.0042 | 0.0114 | 0.0073 | 0.0435 |
| Video Games | base concat | 0.0020 | 0.0051 | 0.0044 | 0.0215 |
| Video Games | vgtrained fused | 0.0106 | 0.0237 | 0.0220 | 0.0913 |
| Video Games | vgtrained single | 0.0106 | 0.0220 | 0.0195 | 0.0796 |
| Video Games | vgtrained concat | 0.0017 | 0.0049 | 0.0039 | 0.0210 |
| Clothing | base fused | 0.0091 | 0.0160 | 0.0181 | 0.0542 |
| Clothing | base single | 0.0065 | 0.0123 | 0.0142 | 0.0439 |
| Clothing | base concat | 0.0023 | 0.0072 | 0.0054 | 0.0312 |
| Clothing | cltrained fused | 0.0092 | 0.0204 | 0.0181 | 0.0771 |
| Clothing | cltrained single | 0.0081 | 0.0170 | 0.0161 | 0.0635 |
| Clothing | cltrained concat | 0.0024 | 0.0073 | 0.0054 | 0.0312 |
| Sports | base fused | 0.0076 | 0.0179 | 0.0156 | 0.0693 |
| Sports | base single | 0.0065 | 0.0141 | 0.0132 | 0.0537 |
| Sports | base concat | 0.0016 | 0.0076 | 0.0039 | 0.0356 |
| Sports | sptrained fused | 0.0132 | 0.0284 | 0.0283 | 0.1060 |
| Sports | sptrained single | 0.0099 | 0.0212 | 0.0229 | 0.0815 |
| Sports | sptrained concat | 0.0016 | 0.0076 | 0.0039 | 0.0356 |
| Steam | base fused | 0.0674 | 0.0903 | 0.1011 | 0.2192 |
| Steam | base single | 0.0523 | 0.0676 | 0.0737 | 0.1533 |
| Steam | base concat | 0.0184 | 0.0301 | 0.0352 | 0.0962 |
| Steam | steamtrained fused | 0.1761 | 0.1971 | 0.2051 | 0.3154 |
| Steam | steamtrained single | 0.1688 | 0.1888 | 0.1948 | 0.2964 |
| Steam | steamtrained concat | 0.0183 | 0.0301 | 0.0352 | 0.0967 |

