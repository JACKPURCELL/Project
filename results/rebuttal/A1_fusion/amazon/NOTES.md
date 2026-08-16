# NOTES — A1 / A2 / A3 / B4 on Beauty

## (1) What the result is

**Table A reproduces the paper.** INTENT-Q 0.0380 against the published 0.0390 on the same 2,048
rows; the residual is decode nondeterminism, quantified below.

**A1 — there is no oracle inflation on Beauty, at all.** Beauty has one held-out purchase per
sample, so the gold label routes but narrows nothing: the published number and the routing-oracle
row are the *same* measurement. Fusing all four lanes with no label anywhere scores 0.0387
(`zmax`) to 0.0392 (`rrf10`) against the oracle-routed 0.0380 — a paired gap of **−0.0012
[−0.0050, +0.0025], p = 0.517**. Removing the oracle costs nothing measurable, and the point
estimate goes the other way. This is the strongest available answer to A1's central charge.

**The effect decomposes cleanly**, all on the same rows, no label read:

| step | arm | NDCG@10 (MACRO) | vs the arm above |
|---|---|---|---|
| do nothing | no-generation (concat-ctx) | 0.0109 | — |
| generate one blended query, zero-shot | base single-query | 0.0227 | +0.0117 [+0.0063, +0.0173], p < 0.001 |
| decompose into 4 lanes, zero-shot | base per-intent + `zmax` | 0.0271 | +0.0044 [−0.0002, +0.0092], p = 0.062 |
| train the decomposed policy | **INTENT-Q + `zmax`** | **0.0387** | **+0.0160** vs base single-query, p < 0.001 |
| train the blended policy instead | trained single-query (step 240) | 0.0107 | −0.0119 vs base single-query, p < 0.001 |

**B4 — the per-intent column, filled in** (published protocol):

| Arm | personalized | complementary | trending | brand_loyalty | MACRO |
|---|---|---|---|---|---|
| no-generation (concat-ctx) | 0.0157 | 0.0021 | 0.0050 | 0.0210 | 0.0109 |
| base per-intent | 0.0234 | 0.0048 | 0.0084 | 0.0507 | 0.0218 |
| base single-query | 0.0132 | 0.0132 | 0.0111 | 0.0532 | 0.0227 |
| trained single-query | 0.0104 | 0.0060 | 0.0060 | 0.0205 | 0.0107 |
| INTENT-Q | 0.0285 | 0.0300 | 0.0157 | 0.0777 | 0.0380 |

The predicted pattern holds: every single-query arm is carried by Brand-loyalty, and INTENT-Q's
largest relative gains are on the lanes a single query starves — Complementary 0.0132 → 0.0300 and
Personalized 0.0132 → 0.0285.

**A3 — greedy is reproducible to about ±0.001.** Re-running the published protocol from a fresh
dump left 2,019/2,048 rows bit-identical and moved 29 (10 up, 19 down); macro shifted −0.0010
[−0.0026, +0.0002], p = 0.115. vLLM's greedy path is not invariant to batch composition.

**Fusion strategies rank stably**: `rrf10` ≈ `zmax` > `interleave` ≈ `rrf60` > `budget_split`.
`budget_split` is worst on every task and should not be the reported method.

## (2) Does it support the paper's claims?

Mostly yes, and the oracle defence is now a measurement. But two claims need requoting.

- *Supported*: the headline. INTENT-Q beats every baseline under a protocol a deployed system could
  actually run, by margins whose CIs are nowhere near zero.
- *Supported*: "the oracle-routed MACRO is not inflated" — on Beauty this is exact, not an argument.
- *Overstated*: the H1 gap. Against the trained single-query arm it reads +0.0273; against a
  single-query baseline that RL has not destroyed it is **+0.0160**.
- *Missing*: that decomposition alone, zero-shot, buys +0.0044 at p = 0.062. The paper reads as
  though decomposition is the mechanism; the measurement says training the decomposed policy is.

## (3) What the text should say

1. Add the no-oracle row to the Beauty table with its p value. It costs one line and removes the
   most serious objection in either review.
2. Report the five-step decomposition above. It is a better argument for the method than the
   headline alone, because it shows *where* the effect enters.
3. Requote the H1 gap against `base single-query` (or against E1's stabilised rerun once it exists),
   and say plainly that the trained single-query arm at step 240 is indistinguishable from no
   generation at all (p = 0.930).
4. Fill in the per-intent column (B4). There was never a reason for the `n/a`s.
5. State the greedy-reproducibility figure (±0.001) rather than implying exact reproducibility.

## Counter-intuitive things worth flagging

- **RL helps a decomposed policy and hurts a blended one on the same task, data, reward and
  budget.** That asymmetry is a stronger form of the paper's thesis than the score gap, and it is
  not currently claimed.
- **Fusing four lanes beats being told which one to read.** The non-gold lanes are not noise; they
  retrieve the target often enough that discarding them costs more than routing to the right one
  gains.
- **The zero-shot base per-intent arm beats the *trained* single-query arm** (0.0271 vs 0.0107).
