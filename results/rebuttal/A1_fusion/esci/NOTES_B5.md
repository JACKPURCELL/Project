# NOTES — B5: the no-RL trivial pipeline on ESCI

## (1) What the result is

§8.1 says the trained policy learned to copy the query verbatim for Exact and Substitute and to
expand only for Complement. B5 hand-builds exactly that, with no training at all: Exact lane = the
raw query, Substitute lane = the raw query, Complement lane = one zero-shot rewrite from the base
model prompted for companion products.

Published protocol, oracle-routed, same 400 queries:

| lane | raw query | **B5 trivial pipeline** | INTENT-Q (trained) |
|---|---|---|---|
| exact | 0.5277 | 0.5273 | 0.5290 |
| substitute | 0.1457 | 0.1461 | 0.1455 |
| complement | 0.0862 | **0.1025** | 0.1192 |
| **MACRO** | 0.2532 | **0.2586** | 0.2646 |

Paired over rows, 10,000 resamples:

| comparison | Δ NDCG@10 | 95% CI | p | up / down / tied |
|---|---|---|---|---|
| trivial − raw | +0.0054 | [−0.0015, +0.0124] | 0.121 | 116 / 106 / 978 |
| INTENT-Q − raw | +0.0114 | [+0.0047, +0.0185] | **0.001** | 246 / 186 / 768 |
| INTENT-Q − trivial | +0.0059 | [−0.0014, +0.0137] | **0.113** | 250 / 220 / 730 |

**One hand-written prompt, zero training, recovers about half of INTENT-Q's entire gain over the
raw query — and INTENT-Q's remaining margin over it is not significant** (+0.0059, p = 0.113).

## (2) Does it support the paper's claims?

It supports §8.1's *description* of what the policy learned and undercuts any reading of ESCI as
evidence that RL is necessary there. On this task RL's contribution is essentially the discovery of
the null action, which a person can write down in three lines.

## (3) What the text should say

Report B5 in §8.1 as a deliberate self-check. The right framing is: *"on ESCI, RL's contribution is
that it discovered the null action automatically, not that it beat a hand-written rule — a trivial
pipeline built from our own §8.1 description reaches 0.2586 against our 0.2646, and the difference
is not significant."* Disclosing this strengthens §8.1's narrative and removes a result a reviewer
could otherwise derive and present as a refutation.

Taken with A1 (INTENT-Q ties the raw query under the label-free protocol) and A2 (the
natural-frequency weighting is a tie), the honest ESCI position is: **the per-relation
decomposition raises Complement-lane reachability, and nothing about ESCI supports an end-to-end
claim.**

## A measurement note

The Exact and Substitute lanes of B5 use byte-identical query text to the `raw` arm, yet score
0.5273 / 0.1461 against 0.5277 / 0.1457. The retriever service batches its forward pass, and the
batch composition differs between the two arms (400 unique strings vs 800), so identical text can
return embeddings that differ in the last bits and move a handful of near-tied ranks. It is the
same class of effect as the ±0.001 greedy-decode nondeterminism in A3, and it sets the resolution
floor for any ESCI comparison at roughly ±0.0005.
