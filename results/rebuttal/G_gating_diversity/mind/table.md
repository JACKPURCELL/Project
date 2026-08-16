# G3 gating upper bound and G5 diversity: mind

- 2048 rows, fusion `rrf60`, offline from the §0 artefacts.

## G3 — what a lane gate could buy, before training one

Full fusion over all 4 lanes scores NDCG@10 = **0.4051** (pooled). Each policy below runs only k lanes per sample. `oracle-best-k` is an upper bound and is `# ORACLE — diagnostic only`; the rest are deployable rules.

> The oracle row picks, per row, the lane subset that maximises **the test metric itself**. It is therefore optimistically biased — it maxes over noise as well as over signal — and no gate that cannot see the label can be guaranteed to reach it. Read it as *an upper bound on the headroom*, not as an achievable target.

| policy | k | NDCG@10 | % of full fusion retained | avg lanes |
|---|---|---|---|---|
| oracle-best-k (upper bound) | 1 | 0.5952 | 146.9% | 1.00 |
| top-k by max retrieval score | 1 | 0.4076 | 100.6% | 1.00 |
| top-k by similarity to single-query | 1 | 0.4160 | 102.7% | 1.00 |
| fixed: k most frequent intents | 1 | 0.4018 | 99.2% | 1.00 |
| random k lanes | 1 | 0.4110 | 101.4% | 1.00 |
| oracle-best-k (upper bound) | 2 | 0.5649 | 139.5% | 2.00 |
| top-k by max retrieval score | 2 | 0.4143 | 102.3% | 2.00 |
| top-k by similarity to single-query | 2 | 0.4164 | 102.8% | 2.00 |
| fixed: k most frequent intents | 2 | 0.4048 | 99.9% | 2.00 |
| random k lanes | 2 | 0.4036 | 99.6% | 2.00 |
| oracle-best-k (upper bound) | 3 | 0.4899 | 120.9% | 3.00 |
| top-k by max retrieval score | 3 | 0.4098 | 101.2% | 3.00 |
| top-k by similarity to single-query | 3 | 0.4160 | 102.7% | 3.00 |
| fixed: k most frequent intents | 3 | 0.4068 | 100.4% | 3.00 |
| random k lanes | 3 | 0.4056 | 100.1% | 3.00 |
| all lanes | 4 | 0.4051 | 100.0% | 4.00 |

## G5 — exposure diversity, coverage and popularity bias of the final top-10

Computed on the fused list each arm actually returns, so it is a property of the deployed system rather than of a lane.

| arm | unique items in all top-10s | coverage of the reachable universe | mean popularity pct | Gini of exposure | category entropy (bits) |
|---|---|---|---|---|---|
| base single-query | 2,384 | 44.35% | 0.921 | 0.688 | 3.14 |
| trained single-query | 2,377 | 44.22% | 0.923 | 0.689 | 3.10 |
| INTENT-Q | 2,311 | 42.99% | 0.925 | 0.709 | 3.16 |

Popularity percentile is over items that appear in the interaction log at all (1.00 = most-purchased/clicked). Gini is over how often each item is shown across the whole test set: higher = exposure concentrated on fewer items.

