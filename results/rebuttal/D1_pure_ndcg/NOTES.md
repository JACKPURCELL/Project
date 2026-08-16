# NOTES — D1: the matched pure-NDCG control on Beauty

One variable changes: `ndcg_weight 0.6 -> 1.0`, `auc_weight 0.4 -> 0.0`. Base model, intent set,
retriever, data, seed, batch sizes, LR, KL, `rollout.n` and the 400-step budget are the launcher's
defaults, i.e. byte-identical to the published arm, which therefore needed no re-run.

**Evidence gate passed**: at step 400 the validation score equals `ndcg + 0.02·format` to within
0.0000, so the pure-NDCG reward really was in force. A run that had silently kept 0.6/0.4 would
have failed this, and a clean exit code would not have told us either way.

## (1) What the result is

§8.2 argues that truncated NDCG alone would sit in a zero-reward region on a full catalogue, so the
dense global-rank term is what makes learning possible at all. **The measurement does not support
that.**

| | combined 0.6·NDCG@500 + 0.4·grank | pure 1.0·NDCG@500 |
|---|---|---|
| val NDCG@500, step 0 → 400 | 0.0537 → 0.0676 | 0.0604 → 0.0611 |
| val mean target rank, step 0 → 400 | 11,301 → **7,576** | 11,153 → **8,440** |
| val rows inside the @500 cutoff at step 0 | 25.8% | 25.0% |

Pure NDCG **learns**: its mean target rank improves by 2,713 places over training. It does not sit
at zero, because at the @500 cutoff the paper actually trains with, a quarter of rows already
produce non-zero reward at initialisation. That was measurable before the run and agrees: on the
base model's own dump, 22.6% of Beauty rows have the target inside rank 500.

The claim *would* hold at @10 — only **3.8%** of Beauty rows start with the target in the top ten —
but the paper does not train at @10. See `results/rebuttal/F3_appendix/appendix_repro.md` for the
full cutoff table.

What the combined reward does buy is a better deep tail: final mean target rank 7,576 against
8,440, roughly 10% better, and a higher final NDCG@500.

### The 2,048-row protocol, which is what settles it

The curves above are 128-row validation numbers, and HANDOFF §6 is explicit that this set has
reversed the sign of intent-level results before. The D1 checkpoint was therefore merged and run
through the real protocol (oracle-routed, identical rows, greedy):

| arm | NDCG@10 (MACRO) | median rank | mean rank | rank ≤500 | rank ≤100 |
|---|---|---|---|---|---|
| combined 0.6·NDCG + 0.4·grank (published) | **0.0380** | **2,220** | **8,166** | 33.1% | 17.9% |
| pure 1.0·NDCG@500 (D1) | 0.0322 | 2,358 | 8,588 | 31.3% | 17.2% |

Paired: **−0.0058 [−0.0110, −0.0007], p = 0.026**, with 1,912 of 2,048 rows tied. The protocol
agrees with the validation curves in direction and settles the magnitude: the dense term is worth
about 15% of the macro, and the pure-NDCG arm is a *working* policy — it takes the median target
rank from the base model's 4,726 to 2,358.

## (2) Does it support the paper's claim?

Not as stated. §8.2 says the dense term is necessary to escape a zero-reward region; the controlled
experiment says NDCG@500 alone trains, just less well.

## (3) What the text should say

Narrow the claim to what the experiment shows, which is still a real contribution:

> *"A truncated NDCG reward carries no gradient wherever the target falls outside the cutoff, and
> on Beauty that is 77% of rows at initialisation even at @500 (96% at @10). Adding a dense
> global-rank term supplies signal on those rows; in a matched control that changes only the reward
> weights, it improves the final mean target rank from 8,440 to 7,576."*

Then either drop "escapes a zero-reward region" or restate it as the @10 fact with the number
attached. And state the cutoff rationale (D3), which is currently missing entirely: MIND trains at
@10 because it ranks a ~36-item pool; Beauty and ESCI train at @500 because an @10 signal would be
zero on almost every rollout.

## Counter-intuitive things worth flagging

- **The pure-NDCG arm starts *higher* on val NDCG@500 than the combined arm** (0.0604 vs 0.0537 at
  step 0). Both are the same base model, so this is 128-row noise — and it is a good illustration of
  why that set cannot carry the conclusion.
- The combined arm's advantage is on **mean rank**, a tail statistic, not on the cutoff-restricted
  metric it shares with the pure arm. That is the shape you would expect if the dense term is doing
  tail optimisation rather than rescuing a dead reward.
