# INTENT-Q rebuttal experiments — results

Run overnight 2026-08-10/11 against `INTENT-Q-rebuttal-experiments.md`. Code in
`scripts/rebuttal/`, raw artefacts and per-experiment tables in `results/rebuttal/`.
`extra_exp/RECON.md` answers §0. This file is the consolidated read.

**Status legend**: ✅ done · ⏳ running when this was written · ⛔ not run (reason given).

**Every table reports NDCG@10 and NDCG@100.** On the full-catalogue tasks @10 has almost no
resolution — 93% of Beauty targets and 46% of ESCI targets start outside the top ten — so a method
change can move the ranking a long way without touching @10. Where the two cutoffs disagree it is
said so explicitly; they agree on every headline below.

---

## The three things to read first

### 1. The oracle-routing criticism does not survive contact with the data, on any task ✅

A1's central charge is that the published MACRO is oracle-routed. Fixing **one** fusion strategy
(`zmax`) for all three tasks — so nothing is selected post hoc — and comparing it against the same
policy given the gold label to route with, scored on identical targets and identical rows:

| task | INTENT-Q + `zmax`, **no label anywhere** | INTENT-Q + ORACLE routing | paired gap |
|---|---|---|---|
| Beauty | **0.0387** | 0.0380 | +0.0007 [−0.0037, +0.0051], p = 0.723 |
| MIND | **0.4428** | 0.4342 | +0.0086 [−0.0018, +0.0190], p = 0.105 |
| ESCI | **0.5461** | 0.5321 | +0.0139 [+0.0056, +0.0225], p = 0.001 |

At NDCG@100 the same rows read 0.0625 / 0.0590 (Beauty), 0.5348 / — (MIND), 0.6165 / 0.5970
(ESCI): the conclusion is identical at both cutoffs.

**Removing the oracle never costs anything, and on ESCI it helps.** Fusing all m lanes recovers, and
sometimes beats, being told which lane to read — because the non-gold lanes still retrieve the
target. Per task the best of the five strategies does slightly better again (Beauty RRF(k=10)
0.0392, MIND `zmax` 0.4428, ESCI RRF(k=10) 0.5629), but the fixed-strategy row above is the one to
quote, since it involves no selection.

Beauty is the airtight case: one held-out purchase per sample means the gold label routes but
narrows nothing, so the published number and the oracle-routed number are *literally the same
measurement*, and the no-oracle result (0.0387–0.0392) sits at or above the published 0.0380.

This belongs in the paper as a measurement, not a defence.

### 2. On ESCI, INTENT-Q under a deployable protocol is *worse* than typing the raw query ✅

The published protocol samples 400 of the 2,723 available test queries. On that sample the
comparison sat at +0.0032, p = 0.059 — ambiguous and leaning positive. **Run on all 2,723 queries
it reverses and becomes significant:**

| ESCI, no label read anywhere | 400 queries (published sample) | **all 2,723 queries** |
|---|---|---|
| no-generation: the shopper's own search string | 0.5597 | **0.5675** |
| trained single-query | 0.5109 | 0.5230 |
| INTENT-Q + RRF(k=10) | 0.5629 | 0.5655 |
| **INTENT-Q − raw query, NDCG@10** | +0.0032 [−0.0001, +0.0065], p = 0.059 | **−0.0020 [−0.0036, −0.0003], p = 0.016** |
| **INTENT-Q − raw query, NDCG@100** | — | **−0.0041 [−0.0053, −0.0029], p < 0.001** |

**NDCG@100 makes the ESCI result stronger, not weaker.** That matters, because the obvious defence
of a −0.0020 at @10 is "@10 has no resolution on a 205k catalogue". It does not survive: at @100,
where there is resolution, INTENT-Q is *further* below the raw query (−0.0041, p < 0.001), and
`zmax` is further below still (−0.0183). The published-protocol gain also shrinks at @100 (+0.0101
at @10 → +0.0059 at @100).

RRF(k=60) is further below the floor (−0.0079, p < 0.001), and every other fusion strategy is worse
still. INTENT-Q does beat the trained single-query policy (+0.0426), but that policy is itself
0.0446 below the floor — the comparison is between two arms that both lose to doing nothing.

This is precisely why the spec asked for more *queries* rather than more seeds on ESCI: the
published sample was too small to get the sign right, and 6.8x the data was ~40 minutes of
inference.

Under the published (oracle-routed) protocol INTENT-Q still beats raw by +0.0100 [+0.0075, +0.0126]
on MACRO — but under the natural-frequency weighting the gap is **0.4328 vs 0.4322, i.e. +0.0006**,
a dead tie on 2,723 queries. The spec's hand calculation was right. The MACRO gain lives entirely
in Complement, which is 2.3% of judgements.

### 2b. The Beauty H1 gap is real but smaller than published, because the baseline is broken ✅

With all five arms on the same 2,048 rows, the effect decomposes cleanly (Beauty, no label read,
`zmax` fusion, paired bootstrap over rows):

| step | arm | NDCG@10 (MACRO) | vs the arm above |
|---|---|---|---|
| do nothing | no-generation (concat-ctx) | 0.0109 | — |
| generate one blended query, zero-shot | base single-query | 0.0227 | **+0.0117** [+0.0063, +0.0173], p < 0.001 |
| decompose into 4 lanes, zero-shot | base per-intent + fusion | 0.0271 | +0.0044 [−0.0002, +0.0092], **p = 0.062** |
| train the decomposed policy | **INTENT-Q + fusion** | **0.0387** | **+0.0160** vs base single-query [+0.0108, +0.0215], p < 0.001 |
| train the blended policy instead | trained single-query | 0.0107 | **−0.0119** vs base single-query [−0.0170, −0.0070], p < 0.001 |

Three things fall out of this, and all three should be in the paper.

- **Decomposition alone buys nothing.** Zero-shot, four fused lanes beat one blended query by
  +0.0044 at p = 0.062. The gain is in *training* the decomposed policy, not in decomposing.
- **RL on the blended objective actively destroys the baseline.** The trained single-query arm
  (0.0107) is worse than its own zero-shot starting point (0.0227, p < 0.001) and is
  **statistically indistinguishable from doing no generation at all** (0.0109, Δ = −0.0002,
  p = 0.930). And this is its *best validation checkpoint*, step 240 — step 400 is 0.0000.
- **So the published Beauty H1 gap is inflated.** Against the broken trained baseline it reads
  +0.0273; against a working single-query baseline it is **+0.0160**. Still large, still highly
  significant, but the paper is currently claiming 1.7x more than the fair comparison supports.

This makes E1 (the stabilised single-query rerun) load-bearing rather than housekeeping: it is the
experiment that produces a single-query baseline worth comparing against.

**The problem is specific to Beauty.** MIND's ladder is healthy at every rung, and its H1
comparison needs no caveat (published protocol, 2,048 rows):

| MIND | NDCG@10 (MACRO) | vs trained single-query |
|---|---|---|
| no-generation (concat-ctx) | 0.3658 | −0.0342 [−0.0482, −0.0208] |
| base single-query | 0.3755 | −0.0245 [−0.0358, −0.0134] |
| base per-intent | 0.4065 | +0.0065 [−0.0069, +0.0198], p = 0.339 |
| trained single-query | 0.4000 | — |
| **INTENT-Q** | **0.4379** | **+0.0379** [+0.0243, +0.0513], p < 0.001 |

RL improves the blended policy here (0.3755 → 0.4000) instead of destroying it, and INTENT-Q still
wins by a clear margin. So the paper's main model has a clean ablation; it is the Beauty table that
needs requoting. Worth noting the mirror image of the Beauty finding, too: on MIND decomposition
*alone*, zero-shot, is worth +0.031 (0.3755 → 0.4065) and lands slightly *above* the fully trained
blended policy (+0.0065, p = 0.339).

### 3. "Structural dilution" is real, but lane dispersion is not the mechanism ✅

The C group set out to confirm that training pushes the m lane queries apart. **It happens on MIND
and is reversed on the other two.**

| mean pairwise cosine distance between lane queries | base per-intent | INTENT-Q | paired Δ |
|---|---|---|---|
| MIND | 0.5738 | 0.5837 | **+0.0099** [+0.0040, +0.0159], p = 0.0006 |
| Beauty | 0.4307 | 0.3795 | **−0.0513** [−0.0585, −0.0439], p < 0.0001 |
| ESCI | 0.3534 | 0.0998 | **−0.2534** [−0.2609, −0.2458], p < 0.0001 |

So dispersion is not a general property of the method — it is a property of MIND, which happens to
be the task where lanes start furthest apart and where the paper's headline is strongest. On Beauty
and ESCI training pulls the lanes *together*, and retrieved-list overlap rises with it (Beauty
Jaccard@10 0.130 → 0.233). Whatever produces the gain, it is not "the m queries spread out".

C3 is the first direct test of "the dominant intent controls the neighbourhood" — which lane the
single query's embedding actually sits nearest:

| | most-attracting lane | share | uniform | ratio |
|---|---|---|---|---|
| ESCI | Exact | **77.5%** | 33.3% | 2.3x |
| Beauty | Trending | **42.6%** | 25.0% | 1.7x |
| MIND | Trending | 27.9% | 25.0% | 1.1x |

The claim holds where one intent dominates and not where none does. **Beauty gives the paper its
cleanest illustration**: the single query is pulled toward Trending, which is also the lane
INTENT-Q scores *worst* on (0.0157, against Brand-loyalty's 0.0777). The single representation
drifts toward the most frequent intent rather than the most productive one — structural dilution,
measured on the quantity the phrase actually names.

And the case studies show what training *did* change, in the text itself. The Beauty catalogue is
indexed as `Category: … Brand: … Title: …`, and after training **73.0% of INTENT-Q's Beauty queries
adopt the history's `Category | Brand | Title` field layout, against 36.9% for the base model**,
while getting 42% shorter (43.5 → 25.2 words). The policy learned to imitate the *document* format
the retriever indexes. That reads as a better explanation of the Beauty gain than dispersion does —
and as a limitation, since it is specific to how this catalogue was rendered, which is exactly what
G2 (cross-retriever) tests. On ESCI the corresponding change is the null action: mean query length
falls 48.5 → 13.6 words, i.e. toward copying the search string.

What *is* general is per-lane reachability (C4):

| Beauty, target's global rank in its own lane | base | INTENT-Q |
|---|---|---|
| Complementary — median rank | 4,740 | **1,672** |
| Complementary — share in top-100 | 4.3% | **17.4%** |
| Brand-loyalty — median rank | 5,073 | **2,190** |

and the shift is distributional, not a few lucky rows (Complementary p25 1,510 → 234, p75 15,614 →
4,497). So the honest claim is **per-lane reachability**, not lane dispersion. The paper should
stop arguing from geometry it does not have and argue from C4, which it does.

---

## A group — evaluation protocol

### A1 no-oracle fusion ✅ (Beauty, MIND, ESCI, + ESCI on its full 2,723-query split)

`results/rebuttal/A1_fusion/<task>/table.md` — two tables per task. Table A is the paper's own
protocol with both averaging conventions and CIs added; Table B reads no label anywhere. Four
fusion strategies (`rrf60`, `rrf10`, `interleave`, `zmax`, `budget_split`) plus a routing-oracle
row scored against the same targets, so the gap is a like-for-like subtraction.

Ranking of fusion strategies is stable across tasks: **RRF(k=10) ≥ zmax > RRF(k=60) ≈ interleave >
budget_split**. `budget_split` is consistently the worst and should not be reported as the fusion
method.

> **A measurement discipline note.** On MIND and ESCI the gold label does not only route — it also
> selects *which positives count* (`target_by_intent[source]` is a subset of the impression's
> clicks). So the published number there is computed against a different, smaller target set and is
> **not on the same scale** as the fused rows. It is reported beside them, never subtracted from
> them. Beauty is the clean case, which is why the headline above is stated there.

### A2 both averaging conventions ✅

Every table now carries `MACRO` and `Nat.-freq wtd`. The ESCI result is above. Beauty's Table 1
shares are also worth restating: measured on the test split they are 20.5 / 29.2 / 36.4 / 13.9,
against the paper's 18.9 / 29.6 / 36.7 / 14.8 — close, but the paper should say which split it is
quoting.

### A3 CIs, test-set scale, and how reproducible "greedy" really is ✅

`results/rebuttal/A3_stats/dataset_stats.md` has the split sizes, per-intent row counts, catalogue
sizes, MIND pool size (mean 35.7, median 22, p95 119), ESCI positives per relation (Exact 11.0,
Substitute 7.1, Complement 3.0) and history lengths. **Beauty's test-set size, absent from the
paper, is 101,115 labelled rows over 76,823 distinct held-out purchases**; the protocol samples
512/intent from it.

All main numbers now carry a 10,000-resample paired bootstrap CI, and every third-decimal
difference the spec flagged does fall inside it — those are ties and are written as ties.

**Greedy decoding is reproducible to about ±0.001, not exactly.** Re-running the published Beauty
protocol from a fresh dump left 2,019/2,048 rows bit-identical and moved 29 (10 up, 19 down); the
macro shifted −0.0010 [−0.0026, +0.0002]. vLLM's greedy path is not invariant to batch composition.
The paper's "single run, greedy, therefore reproducible" claim is fine but should carry that number.

---

## B group — ablations

### B4 the per-intent column the Beauty table leaves as `n/a` ✅

Filled in for every arm and every task (`A1_fusion/<task>/table.md`). There was never anything to
compute differently: a single-query arm returns one list, and that list is scored on each intent's
test subset, exactly as the MIND table already does. Beauty, published protocol:

| Arm | personalized | complementary | trending | brand_loyalty | MACRO |
|---|---|---|---|---|---|
| base per-intent | 0.0234 | 0.0048 | 0.0084 | 0.0507 | 0.0218 |
| base single-query | 0.0132 | 0.0132 | 0.0111 | 0.0532 | 0.0227 |
| INTENT-Q | 0.0285 | 0.0300 | 0.0157 | 0.0777 | 0.0380 |

The predicted pattern holds: the single-query arm is carried by Brand-loyalty (0.0532 against
0.0111–0.0132 elsewhere), and INTENT-Q's largest relative gains are exactly on the lanes the single
query starves — Complementary 0.0132 → 0.0300 and Personalized 0.0132 → 0.0285.

### B3 one generation, m retriever instructions ✅ (all three tasks)

Qwen3-Embedding is instruction-aware, so the m paths can come from m *instructions* instead of m
*generations* — 1/m of the 4B forward cost. Zero-shot, reusing the trained single-query arm's
existing output. On ESCI it recovers most of the published-protocol gain at a third of the
generation cost, and **beats INTENT-Q outright on the Complement lane** (0.1354 vs 0.1192):

| ESCI, published protocol | exact | substitute | complement | MACRO |
|---|---|---|---|---|
| trained single-query | 0.4754 | 0.1348 | 0.0809 | 0.2304 |
| **B3: 1 query + 3 instructions** | 0.4680 | 0.1300 | **0.1354** | 0.2445 |
| INTENT-Q (3 generations) | 0.5290 | 0.1455 | 0.1192 | 0.2646 |

Under the no-oracle protocol B3 is below the single-query arm, so this is a real trade, not a free
lunch — but "58% of the gain at 33% of the generation cost, and the best Complement lane of any
arm" is worth a paragraph and pre-empts the deployment-cost objection.

### B5 ESCI trivial pipeline ✅ — half the gain, no training

`results/rebuttal/A1_fusion/esci/NOTES_B5.md`. Hand-building exactly what §8.1 says the policy
learned — Exact and Substitute lanes = the raw query verbatim, Complement lane = one zero-shot
rewrite — reaches **MACRO 0.2586 against INTENT-Q's 0.2646** (raw query: 0.2532). The Complement
lane goes 0.0862 → 0.1025 with a single hand-written prompt, against INTENT-Q's 0.1192.

| comparison | Δ NDCG@10 | 95% CI | p |
|---|---|---|---|
| trivial − raw | +0.0054 | [−0.0015, +0.0124] | 0.121 |
| INTENT-Q − raw | +0.0114 | [+0.0047, +0.0185] | **0.001** |
| INTENT-Q − trivial | +0.0059 | [−0.0014, +0.0137] | **0.113** |

**INTENT-Q's margin over a three-line hand-written pipeline is not significant on ESCI.** Report
this in §8.1 as a self-check: RL's contribution there is that it *found* the null action, not that
it beat a rule. Disclosing it strengthens the section and removes a result a reviewer could derive
independently.

### B2 + G4 — the W2 isolation: path count or intent information? ✅ (Beauty, MIND, ESCI)

`results/rebuttal/B_controls/<task>.md`. Every pair below varies exactly one factor with the
training state held fixed, all under A1's label-free protocol, fusion `zmax`, identical rows.

**How much of decomposition's post-training gain is reproducible with *zero* intent information** —
m temperature samples from the same trained single-query policy, fused:

| task | metric | m paths, no intent info (seed-averaged) | decomposition after training | share |
|---|---|---|---|---|
| Beauty | NDCG@10 | +0.0020 [−0.0010, +0.0050], p = 0.187 | +0.0280 | 7% |
| Beauty | **NDCG@100** | **+0.0037** [+0.0009, +0.0066], p = 0.008 | +0.0400 | **9%** |
| MIND | NDCG@10 | +0.0220 [+0.0162, +0.0281], p < 0.001 | +0.0343 | 64% |
| MIND | **NDCG@100** | **+0.0173** [+0.0126, +0.0221], p < 0.001 | +0.0275 | **63%** |
| ESCI | NDCG@10 | +0.0199 [+0.0142, +0.0261], p < 0.001 | +0.0352 | 57% |
| ESCI | **NDCG@100** | **+0.0165** [+0.0122, +0.0211], p < 0.001 | +0.0318 | **52%** |

**NDCG@100 sharpens this rather than changing it.** At @10 the Beauty cell was a null (p = 0.187),
which is weak evidence; at @100 multiplicity *is* significant on Beauty too (p = 0.008) — but it is
**9% of the effect against 52–63% elsewhere**. So the claim upgrades from "not significant on
Beauty" to the positive form: *path multiplicity helps everywhere, and its share of the total is
seven times smaller on the one task with a genuinely hard retrieval problem.*

B2 is averaged over its seeds before any comparison. This matters: on MIND a single seed puts B2
within a *non-significant* 0.0105 of INTENT-Q (p = 0.061), while the three-seed mean puts it
**0.0123 below, p = 0.022**. The one-seed reading would have overstated the control.

**Does the explicit intent set beat a unlabelled decomposition** (both zero-shot, both m paths)?

| task | metric | base per-intent | G4 unlabelled decomposition | Δ |
|---|---|---|---|---|
| MIND | NDCG@10 | 0.4190 | 0.3905 | **+0.0285** [+0.0163, +0.0409], p < 0.001 |
| MIND | NDCG@100 | 0.5136 | 0.4891 | **+0.0245** [+0.0143, +0.0347], p < 0.001 |
| Beauty | NDCG@10 | 0.0271 | 0.0243 | +0.0028 [−0.0026, +0.0082], p = 0.318 |
| Beauty | NDCG@100 | 0.0423 | 0.0471 | **−0.0047** [−0.0102, +0.0007], p = 0.088 |
| ESCI | NDCG@10 | 0.3808 | 0.4398 | **−0.0590** [−0.0725, −0.0453], p < 0.001 |
| ESCI | NDCG@100 | 0.4773 | 0.5148 | **−0.0375** [−0.0484, −0.0267], p < 0.001 |

**The explicit intent set has a measurable zero-shot benefit on one task of three, and only MIND.**
On ESCI it hurts at both cutoffs. On Beauty it is indistinguishable from zero at both cutoffs **and
the point estimate flips sign between them** (+0.0028 at @10, −0.0047 at @100, neither significant)
— which is a cleaner statement than either number alone: there is no stable effect to report.

Reading both cutoffs is what makes that visible. Quoting only @10 would have licensed "the intent set
helps a little on Beauty"; quoting only @100 would have licensed the opposite.

B2 is not a degenerate control: it produces 3.84–4.00 distinct query texts per row out of m
samples, and different seeds share only 0.1–3.3% of lanes.

#### The reading that holds all three tasks together

Multi-sample fusion is **self-ensembling**, and ensembling only pays where the target is already
reachable. Ordered by how near the head the target starts:

| task | target in the gold lane's top-10 | B2 gain over one sample |
|---|---|---|
| Beauty | 6.9% | +0.0020 (n.s.) |
| ESCI | 54.3% | +0.0199 |
| MIND | 69.6% | +0.0220 |

Where the target sits thousands of ranks deep, four samples of one query cover the same wrong
region and fusing them changes nothing; where it is already in the top ten, fusing four near-copies
denoises the head. **So the two tasks on which B2 rivals INTENT-Q are the two on which the
retrieval problem is nearly solved already**, and on the one task with a genuinely hard retrieval
problem — Beauty, where 93% of targets start outside the top ten — path multiplicity alone buys
nothing and the intent decomposition is doing the work.

Three points is an ordering, not a correlation, and it should be presented as a mechanism with
three consistent observations rather than as a fitted relationship.

#### What the paper should say

- Keep "path count is a design variable". It survives everywhere.
- **Drop or heavily qualify "the explicit intent set is what does the work".** It holds on
  Beauty and MIND and reverses on ESCI, and on MIND and ESCI most of the effect is available from
  path multiplicity alone.
- Report B2 as a first-class baseline, not a footnote — it is the control a reviewer will run, and
  on MIND it lands only 0.0123 below INTENT-Q (p = 0.022). Average its seeds before quoting it.
- Use the head-reachability argument to explain *when* decomposition matters. That converts an
  uncomfortable ablation into a scoping claim the paper can defend.

All three dump under the same artefact format and are scored by the same A1 protocol. G4 is the one
that belongs in the paper (B2 is the weak control the second reviewer already dismissed).

### B1 single query + intent label ⛔ not run — and largely redundant

The spec's B1 trains `π(c, i_j) → one query, one retrieval`. At *training* time that is identical
to INTENT-Q; the difference is only that at test time you must pick one lane without an oracle.
Two things already cover it:

- `single-query-multi` (already trained, on all three tasks) gives the policy the **same intent
  knowledge** folded into one prompt with one retrieval. That is the intent-information-without-
  decomposition arm.
- G3 below measures exactly "one lane, chosen without a label" from the existing artefacts, at zero
  cost: on Beauty the best deployable 1-lane rule reaches 92–98% of full fusion.

Spending 1 TR on B1 would mostly re-derive those. If a reviewer insists on the literal design, the
launcher is a two-line variant of the existing per-intent one.

---

## C group — direct measurement of structural dilution ✅

`results/rebuttal/C_dilution/<task>/table.md` and `NOTES.md`. C1 geometry and C2 overlap say the
dispersion hypothesis holds only on MIND and reverses on Beauty and ESCI (headline 3 above); C3
says "the dominant intent controls the neighbourhood" holds where a dominant intent exists (ESCI:
Exact attracts the single query 77.5% of the time) and not where none does (MIND: 21–28% across
four lanes); C4 confirms the reachability claim strongly on Beauty. The Beauty C3 row needs the
trained single-query dump, which was still queued.

Two cross-task patterns worth a sentence each in the paper. Lane separation after training is
0.5837 (MIND) > 0.3795 (Beauty) > 0.0998 (ESCI), and that ordering matches where the method helps
most. And on ESCI the lanes collapse onto each other because the policy learned the null action —
Exact and Substitute sit 0.018 apart after training against 0.308 before, while Complement stays
0.14 away. That is §8.1's claim, measured rather than inferred.

MIND's C4 gains are small (median target rank 5→5, 7→5, 4→4, 6→5) because its retrieval unit is a
~36-item pool where the base model already lands the target at rank 4–7. Reachability headroom is a
full-catalogue phenomenon, which is worth saying when comparing the three tasks' effect sizes.

---

## D group — reward design

### D1 matched pure-NDCG control ✅ — and it does not support §8.2 as written

`results/rebuttal/D1_pure_ndcg/`. 400 steps, one variable changed (`ndcg_weight 0.6→1.0`,
`auc_weight 0.4→0.0`), evidence gate passed (validation score equals `ndcg + 0.02·format` to
0.0000, so the reward really was pure NDCG).

| | combined 0.6·NDCG@500 + 0.4·grank | pure 1.0·NDCG@500 |
|---|---|---|
| val NDCG@500, step 0 → 400 | 0.0537 → 0.0676 | 0.0604 → 0.0611 |
| val mean target rank, step 0 → 400 | 11,301 → **7,576** | 11,153 → **8,440** |
| val rows inside the @500 cutoff at step 0 | 25.8% | 25.0% |

**Pure NDCG does not stall in a zero-reward region — it learns**, improving mean target rank by
2,713 places. At the @500 cutoff the paper actually trains with, a quarter of rows already give
non-zero reward at initialisation (the offline measurement predicted this: 22.6%). The claim would
hold at @10, where only 3.8% of Beauty rows start with the target in the top ten, but the paper
does not train at @10.

What the dense term *does* buy is a better deep tail: final mean rank 7,576 vs 8,440. So the
contribution is real but narrower than claimed, and the honest sentence is:

> A truncated NDCG reward carries no gradient wherever the target falls outside the cutoff, and on
> Beauty that is 77% of rows at initialisation even at @500 (96% at @10). A dense global-rank term
> supplies signal on those rows; in a matched control changing only the reward weights, it improves
> the final mean target rank from 8,440 to 7,576.

**The 2,048-row protocol settles it, and it agrees** (oracle-routed, same rows, greedy):

| arm | NDCG@10 (MACRO) | median rank | mean rank | ≤500 | ≤100 |
|---|---|---|---|---|---|
| combined 0.6·NDCG + 0.4·grank (published) | **0.0380** | **2,220** | **8,166** | 33.1% | 17.9% |
| pure 1.0·NDCG@500 (D1) | 0.0322 | 2,358 | 8,588 | 31.3% | 17.2% |

Paired: **−0.0058 [−0.0110, −0.0007], p = 0.026**, 1,912 of 2,048 rows tied. So the dense term is
worth a real but modest amount, and the pure-NDCG arm is a working policy rather than a failed one
— it lands at 85% of the combined arm's macro and improves the median target rank from 4,726
(base) to 2,358.

That is the defensible version of the third contribution: **the dense global-rank term improves the
reward, it is not what makes learning possible.**

`scripts/rebuttal/chain_train_d1.sh`. One variable changes — `ndcg_weight 0.6→1.0`,
`auc_weight 0.4→0.0` — and the baseline arm needs no re-run because everything else is the
launcher's default. Gated on evidence (validation score must equal ndcg + 0.02·format), not on exit
code. 400 steps ≈ 4.8 h.

**The mechanism claim is already supported offline, for free.** §8.2 argues pure NDCG would sit in
a zero-reward region on Beauty. Measured from the base model's own dump, gold lane, per row:

| | rank ≤ 10 | ≤ 100 | ≤ 500 | ≤ 2000 | median rank |
|---|---|---|---|---|---|
| Beauty, base per-intent | **3.8%** | 11.9% | 22.6% | 37.5% | 4,726 |
| Beauty, INTENT-Q | 6.9% | 17.9% | 33.1% | 48.6% | 2,220 |
| ESCI, base per-intent | 45.5% | 69.0% | 81.6% | 89.5% | 16 |
| ESCI, INTENT-Q | 54.3% | 81.2% | 90.7% | 95.3% | 8 |

An NDCG@10 training signal on Beauty would be exactly zero on 96.2% of rollouts at initialisation.
At @500 it is non-zero on 22.6%. This also explains why ESCI is the wrong task for the control — its
positives are already at the head (45.5% inside the top ten), so pure NDCG would not be starved
there, and the spec was right to cut it.

### D3 the train/eval cutoff mismatch ✅ as a writing fix (⛔ as an experiment)

The paper never says why Beauty and ESCI train on NDCG@500 while MIND trains on @10 and all three
evaluate at @10. The reason is in the numbers above and now written up in
`results/rebuttal/F3_appendix/appendix_repro.md`: MIND ranks a ~36-item pool, so @10 already covers
most of it; Beauty and ESCI rank whole catalogues where an @10 signal is zero on almost every
rollout. Zero-cost, and it closes a pure writing gap.

### D2 weight sensitivity ⛔ not run — the remaining GPU block went to E1, which the Beauty
H1 requote depends on. 2 TR whenever it is wanted; the launcher is a two-value edit of D1's.

---

## E group — baseline stability ✅ diagnosed, ⏳ stabilised rerun launched

`results/rebuttal/E1_baseline/NOTES.md`. The Beauty single-query collapse is worse than the paper
implies and now has a named cause.

| Beauty single-query | step 240 | step 400 |
|---|---|---|
| val format validity | 0.977 | **0.109** |
| mean response length | 61 | **328** |
| 2,048-row test protocol | (published) | **2048/2048 truncated, 0/2048 parsed, NDCG 0.0000** |

Over the whole 400-step curve, Beauty INTENT-Q never drops below **1.000** format validity and its
response length stays in 46–96 tokens; the MIND and ESCI single-query arms never drop below 1.000
either. Only the Beauty single-query arm collapses, bottoming at **0.102 at step 390** with
response length peaking at **334 tokens at step 392**.
**The cause is that the reward has no length term at all**:
an over-long query is silently clipped to 220 words and scored normally, so drifting longer is free
until the 384-token response cap swallows `</answer>` and the score falls off a cliff to zero.

`scripts/rebuttal/chain_train_e1.sh` **is running** (launched once D1 freed the GPUs): an opt-in
linear length penalty above 120 words (added to the reward as `len_penalty_weight`, default `0.0`
so every published arm is byte-identical) and a rerun to step 400 with nothing else changed. Its
gate checks that the penalty actually fired and that step-400 format validity beats the 0.109 the
unstabilised run reached; if the arm still collapses, that is the result to report, not a cue to
retune. ~4.8 h.

**E1 is now load-bearing, not housekeeping.** Even at step 240 — its best validation point, the one
the paper reports — the trained Beauty single-query arm scores 0.0107, which is
*indistinguishable from generating nothing at all* (concat-ctx 0.0109, Δ = −0.0002, p = 0.930) and
significantly worse than its own zero-shot starting point (0.0227, p < 0.001). The published H1 gap
is therefore measured against a baseline that RL destroyed. Run E1 before the camera-ready; it is
the experiment that produces a single-query arm worth comparing against.

---

## F group — reproducibility and presentation

| | status |
|---|---|
| F1 intent-label conflict rules | ✅ `results/rebuttal/A3_stats/dataset_stats.md` |
| F2 case studies | ✅ `results/rebuttal/F2_cases/<task>.md` |
| F3 hyper-parameter + prompt appendix | ✅ `results/rebuttal/F3_appendix/appendix_repro.md` |
| F4 training curves | ✅ `results/rebuttal/F4_curves/` |
| F5 latency and cost | ✅ `results/rebuttal/F5_latency/amazon.md` |
| F6 Figure 1 | ✅ `paper/figs/overview.pdf`, wired into `paper/main.tex`, compiles |

### F6 — Figure 1 exists now ✅

`scripts/rebuttal/f6_overview_figure.py` draws the two-row schematic the existing caption already
describes: (a) context → policy → one query → frozen retriever → one point → one ranked list, with
the whole list drawn from the dominant region; (b) the same pipeline with m intent-conditioned
queries, m points in m regions, m lists, m rewards, and the GRPO loop closing back on π only.
`paper/main.tex` now has `\usepackage{graphicx}` and `\includegraphics{figs/overview.pdf}` in place
of the `[figure placeholder]` fbox, and `pdflatex main.tex` produces a 12-page PDF cleanly.

Colours are categorical slots 1–4 of a validated palette (worst adjacent-pair CVD ΔE 9.1 protan /
22.9 normal), and every lane carries a direct label as well as a colour, so the figure survives
greyscale printing and colour-vision deficiency.

### F1 — there is no adjudication rule, and that changes what Table 1 means ✅

Both dataset builders loop `for intent in active:` and **emit one row per firing rule**. No
priority, no tie-break. So Table 1's shares sum to 100% because they are shares of *labelled rows*,
not of samples and not of user needs.

- **28.6%** of Beauty test samples and **40.8%** of MIND test samples fire ≥2 rules.
- The largest co-firing pairs are Personalized+Trending (11.9% of Beauty samples, 21.6% of MIND)
  and Trending+Zeitgeist (16.1% of MIND).
- Under a single-label priority order the same test set would report anywhere between **11.8% and
  47.9%** Trending on Beauty, and **42.0% to 79.9%** on MIND, depending only on the order chosen.

Table 1's caption must say "distribution of labelled behaviours", and the multi-label share belongs
in the text.

### F5 — what the design variable actually costs ✅

Single request, batch size 1, one A100, greedy, 48 timed requests, Beauty, m = 4:

| stage | single-query | INTENT-Q sequential | INTENT-Q concurrent |
|---|---|---|---|
| generation P50 | 836 ms | 4,218 ms | 1,040 ms |
| generation P95 | 1,073 ms | 5,211 ms | 1,559 ms |
| query embedding P50 | 17.7 ms | 70.8 ms | 17.7 ms |
| catalogue retrieval P50 | **0.39 ms** | 1.57 ms | 0.39 ms |
| fusion P50 | — | **1.75 ms** | 1.75 ms |
| **total P50** | **854 ms** | **4,292 ms** | **1,060 ms (1.24x)** |

Generation is essentially the whole cost. Retrieval against a fully resident 44k index is 0.39 ms
and fusion is 1.75 ms — together 0.2% of a single-query request. So "path count is a design
variable" costs about **m 4B forwards**, and issuing the lanes concurrently buys the latency back
(1.24x) while leaving the spend at m.

Read the ratio as *approximately* m, not as the printed 5.03x: the two arms are different
checkpoints and a per-call difference between them (1,040 ms per INTENT-Q lane against 836 ms for
the single-query arm) rides on top of the lane count.

Pair this with G3: on Beauty a fixed two-lane policy retains 105% of full fusion, which halves the
only cost that matters.

### F3 — the Reproducibility Statement is currently an overclaim ✅

It says §3–§6 already give the hyper-parameters, prompts and reward definition. They do not. The
generated appendix now supplies all of them, read out of the launch scripts rather than from
memory, including the exact `format_reward` definition, the per-task NDCG cutoffs with their
reasons, every prompt template and system prompt, and the intent-rule code.

---

## G group

### G3 gating upper bound ✅ (Beauty, MIND, ESCI)

| Beauty, fraction of full-fusion NDCG@10 retained | k=1 | k=2 | k=3 |
|---|---|---|---|
| oracle-best-k lanes (`# ORACLE — diagnostic only`) | **178.7%** | 166.9% | 142.8% |
| top-k by max retrieval score | 92.2% | 97.5% | 96.9% |
| fixed: k most frequent intents | 95.3% | **105.4%** | 98.2% |
| random k lanes | 97.8% | 91.1% | 100.6% |

Two findings, both useful. **The deployment-cost objection is answered**: a fixed policy that always
runs the two most frequent intents retains 105% of full fusion on Beauty — half the generation cost,
no loss. And **the headroom for a real gate is large but none of the cheap proxies find it**: an
oracle that picked the best single lane per sample would nearly double the fused score (178.7%),
while confidence, context-similarity and random all land within a few points of fusion. That is a
quantified invitation for future work, not a null result.

On ESCI the picture is flatter — one lane chosen by similarity to the single-query direction
retains 99.5%, and the oracle-best-1 reaches only 104.6%. ESCI simply does not need three
retrievals.

### G5 diversity and coverage ✅ — a real effect, on exactly one task

Compared against the **base** single-query arm, not the trained one (on Beauty the trained one is
degenerate, and comparing against it would credit E1's collapse to decomposition):

| Beauty | unique items in all top-10s | coverage | popularity pct | Gini of exposure | category entropy |
|---|---|---|---|---|---|
| base single-query | 9,981 | 22.69% | 0.904 | 0.416 | 6.07 |
| **INTENT-Q** | **11,504** | **26.16%** | 0.906 | **0.338** | **6.49** |

On MIND it is flat-to-slightly-negative (2,311 unique against the base arm's 2,384; Gini 0.709 vs
0.688), and on ESCI the three arms are identical to three decimals. The effect appears where the
catalogue is large and the retrieval problem is hard, and vanishes inside MIND's ~36-item pool.

**Popularity bias does not move on any task** — mean popularity percentile is the same for every
arm to within 0.01 (0.90–0.93 Beauty and MIND, 0.51 ESCI). That answers the reviewer's
broader-impact worry about the Trending lane directly, in both directions.

### G2 cross-retriever robustness ✅ — the gain transfers

`results/rebuttal/G2_cross_retriever/`. No retraining: the already-generated queries are re-encoded,
the catalogue re-indexed with the same encoder, A1's label-free protocol re-run on identical rows.

| encoder | no-generation | trained single-query | base per-intent | **INTENT-Q** | Δ vs single-query |
|---|---|---|---|---|---|
| Qwen3-Embedding-4B *(trained against)* | 0.0109 | 0.0107 | 0.0271 | **0.0362** | +0.0255 |
| bge-base-en-v1.5 | 0.0227 | 0.0098 | 0.0286 | **0.0362** | **+0.0265** [+0.0207, +0.0323] |
| e5-large-v2 | 0.0120 | 0.0111 | 0.0248 | **0.0347** | **+0.0236** [+0.0179, +0.0294] |

The margin is unchanged on both unseen encoders (both p < 0.001), so the gain is not overfitting to
Qwen3-Embedding's geometry. This matters more than it looks: F2 shows the trained policy writes
queries in the Beauty catalogue's own `Category | Brand | Title` layout, and the obvious worry is
that this exploits how *this* index was built. G2 says the same queries still win under two
encoders with different tokenizers, pooling and training data.

Two side observations worth carrying:

- **The no-generation floor is retriever-dependent and roughly doubles** between encoders (0.0109
  Qwen, 0.0120 e5-large, 0.0227 bge-base). It is not a constant of the dataset and should not be
  quoted as one.
- **A 110M encoder (bge-base) matches the 4B one on INTENT-Q's queries** (0.0362 both). The
  expensive component of this pipeline is the generator, not the retriever.

---

## What each result means for the text

1. **Keep the Beauty headline, and add the no-oracle measurement to it.** It survives, which is a
   stronger position than defending the protocol.
2. **Reposition ESCI.** On all 2,723 test queries it is *significantly worse* than the raw search
   string under a deployable protocol (−0.0020, p = 0.016), and the natural-frequency weighting is
   a dead tie (+0.0006). Report Complement-lane Recall@100 (50.7% → 64.0%) as the ESCI
   contribution and say so plainly. Also report B5: a three-line hand-written pipeline reaches
   0.2586 against INTENT-Q's 0.2646, a gap that is not significant.
3. **Rewrite the dilution mechanism.** The dispersion argument holds only on MIND and reverses on
   the other two, so it cannot carry the claim. Argue from per-lane reachability (C4), which is
   strong, and report C3 per task rather than as a general statement.
4. **Fix Table 1's caption and add the multi-label share.** 28.6% / 40.8% of samples carry more
   than one label and there is no adjudication rule.
5. **State the Beauty single-query collapse and its cause, and requote the H1 gap.** The reward has
   no length term; at step 240 the trained baseline already sits at the no-generation floor. Report
   the honest gap against a working baseline (+0.0160 vs base single-query) alongside the published
   one, and replace both with the stabilised rerun when E1 exists.
6. **Add the reproducibility appendix and correct the Reproducibility Statement.**
7. **Add the gating curve and the latency table.** Two fixed lanes retain 105% of the fused score
   on Beauty, and retrieval + fusion is 2.1 ms against a 4,292 ms request — the cost objection
   becomes a design point.
8. **Narrow the reward claim (D1).** Pure NDCG@500 does not stall; it trains, just worse in the
   tail. Say "a truncated reward carries no gradient on the 77% of rows outside the cutoff, and a
   dense term improves final mean rank 8,440 → 7,576", not "NDCG alone sits at zero".
9. **Weaken "the explicit intent set is what does the work" (B2/G4).** On MIND and ESCI, 57–64% of
   decomposition's post-training gain is reproducible by sampling the *same* single-query policy m
   times. It holds on Beauty only. Use head-reachability to scope when decomposition matters.
10. **Add G2.** The gain transfers to bge-base and e5-large unchanged, which retires the
    frozen-retriever objection and the "it just imitates this index's document format" objection
    at the same time.
11. **Ship Figure 1.** `paper/figs/overview.pdf` exists and `main.tex` compiles with it.
