# NOTES — A1 / A2 / A3 on ESCI

## (1) What the result is

**Table A reproduces the paper.** INTENT-Q 0.2646 against the published 0.2644, raw query 0.2532
against 0.2531, trained single-query 0.2304 against 0.2290. Same 400 query ids, same greedy
decoding, prompts rebuilt byte-for-byte. The published protocol's numbers are sound; the question
is only what they mean.

**A2 — the two averaging conventions disagree about the headline.** Under MACRO, INTENT-Q beats
the raw query by +0.0114 [+0.0047, +0.0185], p=0.001 on the published 400-query sample and +0.0100
[+0.0075, +0.0126] on all 2,723. Weighted by Table 1's natural frequencies (Exact 76.1 / Substitute
21.6 / Complement 2.3) the same rows give **0.4368 vs 0.4350 (400 queries) and 0.4328 vs 0.4322
(2,723 queries) — +0.0018 and +0.0006**, a tie either way and a tighter tie with more data. The
spec's hand calculation (0.4365 / 0.4348) was right to three decimals. The entire ESCI headline
lives in the Complement lane, which is 2.3% of observed behaviour.

**A1 — with no intent label anywhere, INTENT-Q is *worse* than typing the shopper's own query into
the retriever.** On the published 400-query sample, RRF(k=10) scores 0.5629 against the raw query's
0.5597: +0.0032 [-0.0001, +0.0065], p=0.059 — ambiguous, leaning positive, with 342 of 1,200 rows
exactly tied. **On the full 2,723-query test split it reverses and becomes significant: 0.5655 vs
0.5675, i.e. -0.0020 [-0.0040, -0.0002], p=0.016** (`results/rebuttal/A1_fusion/esci_full/`).
RRF(k=60) is further below the floor (-0.0079, p<0.001) and every other fusion strategy is worse
still.

That sign flip is the whole case for expanding the test set instead of adding seeds: the published
sample is 15% of the available queries and was not large enough to get the *direction* right. The
expansion cost about 40 minutes of inference and it is the only thing in this whole set that
changed a conclusion rather than tightening one.

INTENT-Q does clearly beat the trained single-query policy (+0.0426 on the full split) — but that
policy is itself 0.0446 *below* the no-generation floor, so the comparison is between two arms that
both lose to doing nothing.

**The oracle is not what inflates ESCI.** Scored on the same union target set, oracle routing is
**worse** than fusion: -0.0308 [-0.0390, -0.0229], p<0.001. Reading only the gold lane throws away
what the other two retrieved. (The published number, 0.2646, is computed against per-relation
positives — a different, smaller target set — so it is reported beside these rows, never
subtracted from them.)

**A3 — greedy decoding is reproducible, but not exactly.** Re-running the published Beauty
protocol from a fresh dump left 2,019 of 2,048 rows bit-identical and moved 29; the macro shifted
-0.0010 [-0.0026, +0.0002]. vLLM's greedy path is not invariant to batch composition, so "single
run, greedy, therefore reproducible" is true to about ±0.001 and should be stated that way.

## (2) Does it support the paper's claims?

Partly, and less than the current text asserts.

- *Supported*: the per-relation decomposition does raise per-relation reachability. C4 shows the
  Complement lane's median target rank falling 98 → 42 and its top-100 share rising 50.7% → 64.0%
  after training. That is real and it is what the reward optimised.
- *Not supported*: any end-to-end claim on ESCI. Under a protocol a deployed system could actually
  run, three generated queries plus fusion do not beat the raw search string.
- *Not supported as stated*: the MACRO headline. It is dominated by a relation that accounts for
  2.3% of judgements, and the paper does not currently say so in the table.

## (3) If it does not support the claim, what should the text say?

1. Report both averaging conventions in every ESCI table, and say in the caption that the MACRO
   gain is carried by Complement. The paper's own prose already concedes ESCI ties; the table
   should stop implying otherwise.
2. State plainly that on ESCI, *fusing the three lanes is significantly worse than the raw query*
   (-0.0020, p=0.016 on all 2,723 test queries), and reposition ESCI as the task where the
   contribution is **per-relation reachability**, not end-to-end ranking. Recall@100 on the Complement lane (50.7% → 64.0%) is
   the honest headline metric there.
3. Add the routing-oracle measurement as a positive methodological point: on ESCI, oracle routing
   *understates* the system, so the published protocol is not flattering itself here.
4. §8.1's "the policy learns to copy Exact/Substitute verbatim and only expands Complement" is now
   measured, not inferred — see C1: after training the Exact and Substitute lane embeddings sit
   0.018 apart in cosine distance (base: 0.308), while Complement stays 0.14 away.

## Counter-intuitive things worth flagging

- **Training made the lanes converge, not diverge.** Mean pairwise lane distance falls from 0.3534
  to 0.0998 (paired -0.2534, p<0.0001; 1,191 of 1,197 rows down). The C-group hypothesis in the
  spec — that RL should push the lanes apart — is refuted on ESCI. It is refuted for a good
  reason, and that reason is §8.1's null action.
- **One lane retains 99.5% of the fused metric.** Picking the single lane whose query embedding is
  closest to the single-query direction gives 0.5600 against full fusion's 0.5629 (G3). ESCI does
  not need three retrievals.
- **The best fused hit comes from the Complement lane 74% of the time**, even though Complement is
  the rarest relation — because it is the only lane that says anything the raw query does not.
