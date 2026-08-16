# NOTES — E1: the Beauty single-query baseline's late-checkpoint collapse

## (1) What the result is

The collapse is real, is worse than the paper implies, and now has a named mechanism.

**Measured on the 128-row in-training validation set** (`results/rebuttal/F4_curves/table.md`):

| run | step | mean response length | val format validity |
|---|---|---|---|
| Beauty single-query | 100 | 122 | 0.797 |
| Beauty single-query | 200 | 55 | 0.977 |
| Beauty single-query | **240** | 61 | **0.977** |
| Beauty single-query | 300 | 152 | 0.758 |
| Beauty single-query | **400** | **328** | **0.109** |
| Beauty INTENT-Q | 400 | 51 | 1.000 |

**Measured on the 2,048-row test protocol** (`results/rebuttal/raw/amazon__single_trained_s400.jsonl`):
at step 400 the arm is **2048/2048 truncated, 0/2048 parsed, NDCG@10 = 0.0000**. The 128-row
validation set understated it — 0.109 format validity there against 0.000 on the real protocol,
because test contexts are longer.

The collapse is specific: it happens on Beauty, and only to the single-query arm. Checked over the
whole 400-step curve rather than at sampled steps — Beauty INTENT-Q never drops below **1.000**
format validity (response length 46–96 tokens), and neither does the MIND or the ESCI single-query
run. Only Beauty single-query collapses: minimum **0.102 at step 390**, response length peaking at
**334 tokens at step 392**.

**Mechanism, read out of the reward code.** `src/compute_amazon_multi_intent_reward.py` has no
length term at all. `parse_answer` silently truncates a query longer than `max_query_tokens=220`
to 220 words and scores it normally. So growing longer costs the policy *nothing* — until the
response hits the 384-token generation cap, `</answer>` is never emitted, `format_reward` goes to
0, and the entire score goes to 0 regardless of retrieval quality. There is no gradient pushing
back before that cliff, only the cliff.

Why the single-query arm and not INTENT-Q: the per-intent prompt asks for one intent's target and
the reward is computed against that intent's target, so the useful query is short and specific.
The single-query prompt asks the policy to weigh four coexisting intents in one description; the
locally-rewarded move is to cover more of them, which is longer, and nothing charges for it.

## (2) Does it support the paper's claim?

It supports the reviewer, not the paper. The published Beauty table reads INTENT-Q at step 400
against single-query at step 240, and the reason given ("late checkpoints degrade") is accurate but
incomplete: at matched step 400 the baseline does not merely degrade, it scores exactly zero.
Reporting a matched-step comparison against a 0.0000 arm would be meaningless, so the step-240
choice was the right call — but the paper currently presents it as a minor caveat rather than as a
baseline that is broken by an omission in the reward.

## (3) What the text should say

1. State the collapse quantitatively (the two tables above), not as "late checkpoints degrade".
2. Name the cause: **the reward has no length penalty**, so response length is unconstrained until
   the format cliff. This is a property of the reward design, not of the single-query hypothesis,
   and it is fixable.
3. Report the stabilised rerun (below) as the matched-step comparison. If the stabilised baseline
   still loses to INTENT-Q at step 400, the paper's claim is *stronger* than the current table can
   support; if the gap closes, that has to be said.
4. Put the response-length and format-validity curves in the appendix (`results/rebuttal/F4_curves/`).

## Status of the rerun

`scripts/rebuttal/chain_train_e1.sh` is written and ready but **had not been launched** as of this
writing — the single available GPU-hours block went to D1. It adds an opt-in linear length penalty
above 120 words (`len_penalty_weight`, default `0.0`, so every published arm is byte-identical) and
reruns the single-query arm to step 400 with nothing else changed. Its gate checks that the penalty
actually fired and that format validity at step 400 beats 0.109; if the arm still collapses, that
is the result to report, not a cue to retune.

Cost: 1 TR ≈ 4.8 h on 8xA100.
