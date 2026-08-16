# G3 gating upper bound and G5 diversity: esci

- 1200 rows, fusion `rrf60`, offline from the §0 artefacts.

## G3 — what a lane gate could buy, before training one

Full fusion over all 3 lanes scores NDCG@10 = **0.5580** (pooled). Each policy below runs only k lanes per sample. `oracle-best-k` is an upper bound and is `# ORACLE — diagnostic only`; the rest are deployable rules.

> The oracle row picks, per row, the lane subset that maximises **the test metric itself**. It is therefore optimistically biased — it maxes over noise as well as over signal — and no gate that cannot see the label can be guaranteed to reach it. Read it as *an upper bound on the headroom*, not as an achievable target.

| policy | k | NDCG@10 | % of full fusion retained | avg lanes |
|---|---|---|---|---|
| oracle-best-k (upper bound) | 1 | 0.5889 | 105.5% | 1.00 |
| top-k by max retrieval score | 1 | 0.5339 | 95.7% | 1.00 |
| top-k by similarity to single-query | 1 | 0.5600 | 100.4% | 1.00 |
| fixed: k most frequent intents | 1 | 0.4752 | 85.2% | 1.00 |
| random k lanes | 1 | 0.5407 | 96.9% | 1.00 |
| oracle-best-k (upper bound) | 2 | 0.5843 | 104.7% | 2.00 |
| top-k by max retrieval score | 2 | 0.5537 | 99.2% | 2.00 |
| top-k by similarity to single-query | 2 | 0.5602 | 100.4% | 2.00 |
| fixed: k most frequent intents | 2 | 0.5453 | 97.7% | 2.00 |
| random k lanes | 2 | 0.5512 | 98.8% | 2.00 |
| all lanes | 3 | 0.5580 | 100.0% | 3.00 |

## G5 — exposure diversity, coverage and popularity bias of the final top-10

Computed on the fused list each arm actually returns, so it is a property of the deployed system rather than of a lane.

| arm | unique items in all top-10s | coverage of the reachable universe | mean popularity pct | Gini of exposure | category entropy (bits) |
|---|---|---|---|---|---|
| base single-query | 3,812 | 1.85% | 0.514 | 0.015 | 10.54 |
| trained single-query | 3,944 | 1.92% | 0.515 | 0.014 | 10.52 |
| INTENT-Q | 3,959 | 1.93% | 0.513 | 0.010 | 10.53 |

Popularity percentile is over items that appear in the interaction log at all (1.00 = most-purchased/clicked). Gini is over how often each item is shown across the whole test set: higher = exposure concentrated on fewer items.

