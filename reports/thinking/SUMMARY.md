# Does thinking help? — trained policies, three datasets

Both arms re-run through the identical harness, sample and parser; they differ only in the
induced reasoning phase and the token budget (384 → 2048). Control reproduces the published
numbers, which is what licenses reading the deltas.

**These policies have no thinking mode to switch on.** All three are GRPO'd from
`Qwen3-4B-Instruct-2507`, the non-thinking half of the 2507 split, whose chat template has no
`enable_thinking` variable at all — the kwarg every eval script passes has always been dropped
silently. `--thinking` therefore *induces* reasoning: an explicit instruction plus a `<think>`
seed on the response. Neither half works alone (prefix alone strips the `<answer>` wrapper and
scores 0/16; instruction alone is ignored), so this is the weakest intervention that produces a
real trace. See `src/thinking_eval.py`.

## MACRO NDCG@10

| Dataset | published | control | thinking | Δ as-scored | control (parsed only) | thinking (parsed only) | Δ conditional |
|---|---|---|---|---|---|---|---|
| **MIND (news)** | 0.438 | 0.4398 | 0.3880 | **-0.0518** | 0.4407 | 0.4359 | **-0.0048** |
| **Amazon Beauty** | 0.039 | 0.0384 | 0.0261 | **-0.0123** | 0.0384 | 0.0283 | **-0.0101** |
| **ESCI (search)** | 0.264 | 0.2642 | 0.2195 | **-0.0447** | 0.2655 | 0.2603 | **-0.0051** |

*published* = the number in MIDTERM §5; *control* = this run's reproduction.
*parsed only* = mean over rows whose answer parsed (`as-scored ÷ parse rate`); unparsed
rows score exactly 0, so this is an exact decomposition, subject to the parse-rate rounding
in the source tables.

## Reading

**Thinking does not help any of the three. It costs `0.012`-`0.052` MACRO as scored.** There is
no configuration here that improves on the trained control.

**On MIND and ESCI almost the entire loss is format drift, not worse retrieval.** Conditioning
on the rows that parsed shrinks the gap from `-0.052` to `-0.005` (MIND) and `-0.045` to
`-0.005` (ESCI) — that is, ~90% of the headline damage is the policy dropping the `<answer>`
wrapper it was RL'd into, not writing worse queries. Parse rate is what moves: MIND
`0.998 → 0.824` on Personalized, ESCI `1.000 → 0.790` on Exact. Reasoning is simply off-policy
for a checkpoint trained to answer immediately, and the format is the first thing to break.

**On Amazon Beauty the loss is real.** Conditional Δ is `-0.0101` on a base of `0.0384`, a 26%
relative drop that survives the format correction, concentrated in Complementary (`-0.019`,
-64% relative) and Brand-loyalty (`-0.023`, -29%). These are the two intents whose whole job is
to *leave* the obvious neighbourhood of the purchase history; deliberating appears to talk the
policy back toward the literal recent purchase.

**The two intents that do gain are the diagnostic.** Amazon Personalized (`+0.0041`, +13%
relative) and MIND Exploratory (`+0.0156`) are the only conditional improvements. Both reward
picking the right *item* out of a field of near-misses, which is what deliberation is good at;
the intents it hurts reward *breadth*, and a reasoned query converges instead of widening.

**Extending the token budget on its own buys nothing.** The control arm at 384 tokens is
essentially never truncated (MIND parse `0.994`-`1.000`), so the budget was not binding before.
The extension to 2048 is a prerequisite for thinking, not an independent lever: it only stops a
~700-token trace from being cut off and scored 0.

**Caveat on what this does and does not test.** This measures induced reasoning on policies
*trained without it*, which is the honest reading of "turn thinking on for our checkpoints" —
there is no other kind available for these weights. It does not test a natively-trained
reasoner. `Qwen3-4B-Thinking-2507` is cached locally and would answer whether the task benefits
from reasoning *at all*, but it is a different base model, so against our checkpoints it would
confound reasoning with training and is not run here.


### MIND (news)

- trace: **ON**, max_tokens=2048; traces mean 783 tok (max 2048), truncated 157/2048, kept `<answer>` 1838/2048

| intent | control | thinking | Δ | control parse | thinking parse | control (parsed only) | thinking (parsed only) | Δ conditional |
|---|---|---|---|---|---|---|---|---|
| personalized | 0.4114 | 0.3182 | -0.0932 | 0.998 | 0.824 | 0.4122 | 0.3862 | -0.0261 |
| exploratory | 0.4133 | 0.3954 | -0.0179 | 1.000 | 0.922 | 0.4133 | 0.4289 | +0.0156 |
| trending | 0.4863 | 0.4363 | -0.0500 | 1.000 | 0.918 | 0.4863 | 0.4753 | -0.0110 |
| zeitgeist | 0.4482 | 0.4022 | -0.0460 | 0.994 | 0.887 | 0.4509 | 0.4534 | +0.0025 |

### Amazon Beauty

- trace: **ON**, max_tokens=2048; traces mean 658 tok (max 2048), truncated 47/2048, kept `<answer>` 1902/2048

| intent | control | thinking | Δ | control parse | thinking parse | control (parsed only) | thinking (parsed only) | Δ conditional |
|---|---|---|---|---|---|---|---|---|
| personalized | 0.0312 | 0.0349 | +0.0037 | 1.000 | 0.990 | 0.0312 | 0.0353 | +0.0041 |
| complementary | 0.0303 | 0.0102 | -0.0201 | 1.000 | 0.940 | 0.0303 | 0.0109 | -0.0194 |
| trending | 0.0149 | 0.0110 | -0.0039 | 1.000 | 0.870 | 0.0149 | 0.0126 | -0.0023 |
| brand_loyalty | 0.0773 | 0.0485 | -0.0288 | 1.000 | 0.890 | 0.0773 | 0.0545 | -0.0228 |

### ESCI (search)

- trace: **ON**, max_tokens=2048; traces mean 393 tok (max 2048), truncated 7/1200, kept `<answer>` 1078/1200

| intent | control | thinking | Δ | control parse | thinking parse | control (parsed only) | thinking (parsed only) | Δ conditional |
|---|---|---|---|---|---|---|---|---|
| exact | 0.5291 | 0.4064 | -0.1227 | 1.000 | 0.790 | 0.5291 | 0.5144 | -0.0147 |
| substitute | 0.1444 | 0.1336 | -0.0108 | 1.000 | 0.980 | 0.1444 | 0.1363 | -0.0081 |
| complement | 0.1192 | 0.1185 | -0.0007 | 0.970 | 0.910 | 0.1229 | 0.1302 | +0.0073 |
