# NOTES — C group: measuring structural dilution instead of inferring it

Per-task tables in `<task>/table.md`. Everything here is offline arithmetic over the §0 artefacts.

## (1) What the result is

**C1 — the dispersion hypothesis holds on one task of three, and is reversed on the other two.**

| mean pairwise cosine distance between a sample's lane queries | base per-intent | INTENT-Q | paired Δ |
|---|---|---|---|
| MIND | 0.5738 | 0.5837 | **+0.0099** [+0.0040, +0.0159], p = 0.0006 (998 up / 1050 down) |
| Beauty | 0.4307 | 0.3795 | **−0.0513** [−0.0585, −0.0439], p < 0.0001 (1253 of 2048 down) |
| ESCI | 0.3534 | 0.0998 | **−0.2534** [−0.2609, −0.2458], p < 0.0001 (1191 of 1197 down) |

MIND moves in the predicted direction but by a hundredth; Beauty and ESCI move the other way, the
latter by a quarter. Note MIND's per-row sign counts are almost even (998 up, 1050 down) — the
significant mean comes from magnitude, not from a consistent per-row effect.

**C2 — retrieved-list overlap does not fall either.** Beauty Jaccard@10 across lane pairs *rises*
0.1296 → 0.2330 and RBO@100 0.166 → 0.285; ESCI rises 0.213 → 0.698; MIND is flat (0.597 → 0.593).
(MIND's Jaccard@100 is ~0.98 for both arms and carries no information — its retrieval unit is a
~36-item pool, so the top-100 is the whole pool by construction. Only its Jaccard@10 is readable.)
The trained lanes read at least as much of the same region as the base model's lanes do.

**C4 — and yet each lane gets much better at its own target.** Beauty, target's global rank inside
its own lane's list:

| gold intent | arm | median rank | p25 | p75 | top-10 | top-100 |
|---|---|---|---|---|---|---|
| complementary | base | 4,740 | 1,510 | 15,614 | 1.0% | 4.3% |
| complementary | **INTENT-Q** | **1,672** | **234** | **4,497** | **6.1%** | **17.4%** |
| brand_loyalty | base | 5,073 | 296 | 20,422 | 8.4% | 18.4% |
| brand_loyalty | **INTENT-Q** | **2,190** | **76** | **17,311** | **13.1%** | **26.6%** |
| personalized | base → INTENT-Q | 1,944 → 1,403 | | | 4.1% → 5.7% | 16.8% → 18.6% |
| trending | base → INTENT-Q | 9,122 → 6,258 | | | 1.6% → 2.9% | 8.2% → 9.2% |

The quartiles move together with the median, so this is a distributional left-shift, not a handful
of rows crossing a threshold — which is exactly the check C4 was specified to make.

MIND's C4 gains are small by comparison (median rank 5 → 5 personalized, 7 → 5 exploratory, 6 → 5
zeitgeist) because its retrieval unit is a ~36-item pool where the base model already lands the
target at rank 4–7. The room to improve reachability is a full-catalogue phenomenon.

**C3 — "the dominant intent controls the neighbourhood" is true where a dominant intent exists.**
The lane whose query embedding is nearest the trained single-query embedding:

| | most-attracting lane | share | uniform | ratio |
|---|---|---|---|---|
| ESCI | Exact | **77.5%** | 33.3% | **2.3x** |
| Beauty | Trending | **42.6%** | 25.0% | **1.7x** |
| MIND | Trending | 27.9% (range 21.4–27.9) | 25.0% | 1.1x |

On ESCI the single query sits on the Exact direction three quarters of the time — the paper's
sentence, measured. On Beauty it is pulled toward Trending, which is also the lane INTENT-Q scores
*worst* on (0.0157 against Brand-loyalty's 0.0777): the single representation drifts toward the
most frequent intent rather than the most productive one, which is as concrete an instance of
structural dilution as the paper could ask for. On MIND the distribution is essentially flat, so
there the single query is not captured by any one intent.

**Cross-task pattern.** Lane separation after training is 0.5837 (MIND) > 0.3795 (Beauty) > 0.0998
(ESCI), and that ordering matches where the paper's method helps most. On ESCI the collapse is the
null action of §8.1 made visible: Exact and Substitute end up 0.018 apart (base: 0.308) while
Complement stays 0.14 away.

## (2) Does it support the paper's claims?

Split.

- **Supported, strongly**: "decomposition raises per-intent reachability". C4 is the direct
  measurement and on Beauty it is large — Complementary's top-100 share quadruples.
- **Supported where a dominant intent exists**: C3 on ESCI (Exact attracts the single query 77.5%
  of the time). Not supported on MIND, where the distribution is flat.
- **Not supported as a general mechanism**: "training pushes the m queries apart / covers more of
  the catalogue". It happens on MIND by a hundredth with near-even per-row signs, and reverses on
  Beauty and ESCI with tight CIs and consistent per-row sign counts.

The reconciliation is straightforward and worth stating: the base model's lanes are far apart
because they are vague in *different* directions. Training moves all of them onto the region of the
catalogue that actually contains the user's next item, which reduces both dispersion and the
diversity of what is retrieved, while raising every lane's hit rate. On MIND that pull is weaker
because the pool is small and the base model already lands the target at rank 4–7, so the residual
effect of the intent conditioning is visible instead.

## (3) What the text should say

1. Stop resting the mechanism on lane dispersion. The paper implies the fix is that m queries
   spread out; measured, they spread on MIND by a hundredth and contract on Beauty and ESCI. If
   dispersion is mentioned at all it has to be reported per task, with the two reversals.
2. Argue the same conclusion from C4 instead: with one query, the non-dominant lanes' targets sit
   thousands of ranks deep (Complementary median 4,740); with a lane of its own, the same target
   comes to 1,672. That *is* dilution and its removal, measured on the quantity that matters.
3. Report C1/C2 as an honest negative in the analysis section. A paper that measures its own
   proposed mechanism and reports that the mechanism is different reads as careful, and it costs
   nothing here because the headline result is unaffected.
4. Use the cross-task separation ordering as the bridge to §8.1: ESCI's lanes collapse because the
   optimal action there is to copy the query, and that is the same fact §8.1 states qualitatively.

## A mechanism the C group did not look for, but the case studies found

`results/rebuttal/F2_cases/<task>.md` measures the surface form of the queries, and on Beauty it is
the clearest signal of what training did:

| Beauty | queries using the catalogue's `\|` field separator | mean words |
|---|---|---|
| base per-intent (zero-shot) | 36.9% | 43.5 |
| INTENT-Q | **73.0%** | 25.2 |

The Beauty catalogue is indexed as `Category: … Brand: … Title: …`, and the trained policy learned
to write queries in the history's `Category | Brand | Title` layout — shorter, and shaped like a
listing rather than a request. That explains the retrieval gain more directly than any geometric
argument, and it is also a limitation: it is specific to how this catalogue was rendered, which is
precisely what G2 (re-encoding the same queries with bge-base and e5-large) tests. MIND and ESCI
show 0% on both arms — their documents are not pipe-separated — and ESCI's corresponding change is
the null action (48.5 → 13.6 words, i.e. toward copying the query verbatim).

## Counter-intuitive things worth flagging

- Higher lane overlap coincides with better retrieval. Diversity of the retrieved sets is not the
  objective and optimising it would likely hurt.
- The Beauty Personalized↔Brand-loyalty pair is the closest lane pair both before (0.294) and after
  (0.236) training, which is consistent with F1's finding that those two rules co-fire on 5.1% of
  samples — the intents genuinely overlap, in the data and in the queries.
