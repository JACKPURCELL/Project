# G3 gating upper bound and G5 diversity: amazon

- 2048 rows, fusion `rrf60`, offline from the §0 artefacts.

## G3 — what a lane gate could buy, before training one

Full fusion over all 4 lanes scores NDCG@10 = **0.0410** (pooled). Each policy below runs only k lanes per sample. `oracle-best-k` is an upper bound and is `# ORACLE — diagnostic only`; the rest are deployable rules.

> The oracle row picks, per row, the lane subset that maximises **the test metric itself**. It is therefore optimistically biased — it maxes over noise as well as over signal — and no gate that cannot see the label can be guaranteed to reach it. Read it as *an upper bound on the headroom*, not as an achievable target.

| policy | k | NDCG@10 | % of full fusion retained | avg lanes |
|---|---|---|---|---|
| oracle-best-k (upper bound) | 1 | 0.0723 | 176.3% | 1.00 |
| top-k by max retrieval score | 1 | 0.0392 | 95.7% | 1.00 |
| top-k by similarity to single-query | 1 | 0.0335 | 81.7% | 1.00 |
| fixed: k most frequent intents | 1 | 0.0379 | 92.3% | 1.00 |
| random k lanes | 1 | 0.0402 | 98.1% | 1.00 |
| oracle-best-k (upper bound) | 2 | 0.0683 | 166.4% | 2.00 |
| top-k by max retrieval score | 2 | 0.0417 | 101.7% | 2.00 |
| top-k by similarity to single-query | 2 | 0.0381 | 92.9% | 2.00 |
| fixed: k most frequent intents | 2 | 0.0422 | 102.8% | 2.00 |
| random k lanes | 2 | 0.0381 | 92.9% | 2.00 |
| oracle-best-k (upper bound) | 3 | 0.0570 | 139.0% | 3.00 |
| top-k by max retrieval score | 3 | 0.0415 | 101.2% | 3.00 |
| top-k by similarity to single-query | 3 | 0.0413 | 100.7% | 3.00 |
| fixed: k most frequent intents | 3 | 0.0405 | 98.7% | 3.00 |
| random k lanes | 3 | 0.0411 | 100.1% | 3.00 |
| all lanes | 4 | 0.0410 | 100.0% | 4.00 |

## G5 — exposure diversity, coverage and popularity bias of the final top-10

Computed on the fused list each arm actually returns, so it is a property of the deployed system rather than of a lane.

| arm | unique items in all top-10s | coverage of the reachable universe | mean popularity pct | Gini of exposure | category entropy (bits) |
|---|---|---|---|---|---|
| base single-query | 9,981 | 22.69% | 0.904 | 0.416 | 6.07 |
| trained single-query | 6,780 | 15.42% | 0.898 | 0.540 | 5.15 |
| INTENT-Q | 11,478 | 26.10% | 0.907 | 0.340 | 6.47 |

Popularity percentile is over items that appear in the interaction log at all (1.00 = most-purchased/clicked). Gini is over how often each item is shown across the whole test set: higher = exposure concentrated on fewer items.

