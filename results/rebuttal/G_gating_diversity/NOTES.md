# NOTES — G3 (gating upper bound) and G5 (diversity / popularity bias)

Per-task tables in `<task>/table.md`. Both are offline reads of the §0 artefacts, so both were
free; both answer questions the reviewers framed as expensive.

## G3 — what a lane gate could buy

### (1) What the result is

Beauty, as a fraction of the full 4-lane fused NDCG@10:

| policy | k=1 | k=2 | k=3 |
|---|---|---|---|
| oracle-best-k lanes (`# ORACLE — diagnostic only`) | **178.7%** | 166.9% | 142.8% |
| top-k by max retrieval score | 92.2% | 97.5% | 96.9% |
| top-k by similarity to the single-query direction | — | — | — |
| fixed: k most frequent intents | 95.3% | **105.4%** | 98.2% |
| random k lanes | 97.8% | 91.1% | 100.6% |

ESCI is much flatter: one lane picked by similarity to the single-query direction retains 99.5%,
and even the oracle-best-1 reaches only 104.6%.

Two separate findings, and they point in opposite directions:

- **The deployment-cost objection is answered outright.** On Beauty a *fixed, untrained* policy that
  always runs the two most frequent intents retains 105% of full fusion — half the generation cost,
  no measurable loss. On ESCI a single lane retains 99.5%. Nobody has to train a gate to make the
  cost story work.
- **A real gate has large headroom that none of the cheap proxies reach.** An oracle picking the
  best single lane per Beauty sample would score 1.79x full fusion. Confidence (max retrieval
  score), similarity to the single-query direction, and random all land within a few points of
  fusion. So the signal exists and none of the obvious features find it.

  **Caveat that must travel with that number.** The oracle row selects, per row, the lane subset
  that maximises *the test metric itself*, so it maxes over noise as well as over signal and is
  optimistically biased. 1.79x is an upper bound on the headroom, not a target a real gate can be
  promised. Quote it as "up to", and pair it with the observation that three cheap proxies capture
  none of it.

### (2) Does it support the paper?

It supports a claim the paper does not currently make and should: **path count is a design variable
with a measured, and cheap, cost/quality curve.** It also removes a reviewer objection ("did you try
gating?") with a curve instead of a model.

### (3) What the text should say

Add the k-vs-retained curve to the cost discussion, state the 2-lane Beauty result (105% at half
cost), and report the oracle-best-1 headroom (1.79x) explicitly as the size of the prize for future
gating work — with the honest note that three cheap heuristics fail to capture any of it.

## G5 — diversity, coverage and popularity bias

### (1) What the result is

Over the top-10 of every arm's final fused list across the whole test set. The **base**
single-query arm is included as well as the trained one, because on Beauty the trained one is
degenerate (E1) and comparing against it would flatter INTENT-Q for the wrong reason.

**Beauty** (43,982-item catalogue) — a real effect:

| arm | unique items in all top-10s | coverage | mean popularity pct | Gini of exposure | category entropy |
|---|---|---|---|---|---|
| base single-query | 9,981 | 22.69% | 0.904 | 0.416 | 6.07 |
| trained single-query *(degenerate)* | 6,780 | 15.42% | 0.898 | 0.540 | 5.15 |
| **INTENT-Q** | **11,504** | **26.16%** | 0.906 | **0.338** | **6.49** |

Against the fair baseline INTENT-Q shows **15% more unique items, 3.5 points more catalogue
coverage, meaningfully less concentrated exposure (Gini 0.338 vs 0.416) and higher category
entropy**.

**MIND** (per-impression pool; the denominator is the union of the pools actually ranked) — no
effect, slightly negative:

| arm | unique items | coverage of the reachable universe | popularity pct | Gini | category entropy |
|---|---|---|---|---|---|
| base single-query | 2,384 | 44.35% | 0.921 | 0.688 | 3.14 |
| trained single-query | 2,377 | 44.22% | 0.923 | 0.689 | 3.10 |
| INTENT-Q | 2,311 | 42.99% | 0.925 | 0.709 | 3.16 |

**ESCI** — indistinguishable on every measure (unique items 3,812 / 3,944 / 3,959; Gini 0.015 /
0.014 / 0.010; brand entropy 10.54 / 10.52 / 10.53).

**Popularity bias does not move anywhere.** Mean popularity percentile is 0.90–0.93 on Beauty and
MIND and 0.51 on ESCI, and it is the same for every arm on every task to within 0.01.

### (2) Does it support the paper?

Partly, and only on Beauty. The spec hoped for an exposure-diversity upside that could reposition
the paper if A1 went badly. A1 did not go badly, and the diversity result exists on exactly one
task — the one with a large catalogue and a hard retrieval problem. On MIND, where retrieval
happens inside a ~36-item pool, there is nothing to spread and INTENT-Q is marginally *more*
concentrated.

The reviewer's specific worry — that a Trending lane would amplify popularity bias — is **not
borne out**, but neither is the reverse: popularity is flat across arms everywhere.

### (3) What the text should say

- Report the Beauty coverage/Gini/entropy row as a secondary benefit, with the honest scope: it
  appears where the catalogue is large, and not on MIND or ESCI.
- Answer the broader-impact question directly with the popularity numbers: decomposition neither
  increases nor decreases the popularity percentile of what gets shown, on any of the three tasks.
- Do **not** compare against the trained Beauty single-query arm here. It looks like a diversity
  win of 70% and most of that is E1's collapse, not decomposition.
