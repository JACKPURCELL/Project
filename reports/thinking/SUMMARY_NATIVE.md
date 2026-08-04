# Does the task benefit from reasoning? — zero-shot, native thinker vs instruct

`Qwen3-4B-Thinking-2507` against `Qwen3-4B-Instruct-2507`, zero-shot on all three datasets:
same family, same size, same prompts, same greedy protocol — one reasons natively, one has
no thinking mode at all. Neither is GRPO-trained, so this isolates reasoning from training,
which the induced-thinking A/B on our checkpoints could not.

Reduced sample (the thinking arm decodes ~5,200 tokens per row, ~13x our induced traces), and
the balanced draw depends on the sample size, so **both** arms were re-run at this size rather
than comparing against the published 512/intent numbers. Within this table the arms are exact.

## MACRO NDCG@10

| Dataset | instruct (zero-shot) | thinking (zero-shot) | Δ as-scored | instruct (parsed only) | thinking (parsed only) | Δ conditional |
|---|---|---|---|---|---|---|
| **MIND (news)** | 0.3935 | 0.0981 | **-0.2954** | 0.4035 | 0.4960 | **+0.0925** |
| **Amazon Beauty** | 0.0173 | 0.0054 | **-0.0120** | 0.0173 | 0.0071 | **-0.0103** |
| **ESCI (search)** | 0.2017 | 0.2002 | **-0.0015** | 0.2033 | 0.2301 | **+0.0268** |

*parsed only* = mean over rows whose answer parsed (`as-scored ÷ parse rate`); unparsed
rows score exactly 0, so this is an exact decomposition up to the parse-rate rounding in the
source tables.

## Reading

**The conditional column is NOT trustworthy here, and MIND's is worthless.** In the induced-
thinking A/B, parse failures were format drift — roughly independent of how hard the row was —
so conditioning on them was a fair correction. Here the failures are *truncation*: the trace
runs past the 8192-token budget and never reaches an answer. That is strongly correlated with
difficulty, because the model rambles longest exactly where it is least sure. Conditioning
therefore keeps a survivor-biased sample of easy rows and flatters the thinking arm.

**MIND is budget-limited, not measured.** 831/1024 traces hit the cap, mean length 7,729 of
8,192. Personalized retained 7 rows of 256 (parse `0.027`). The `+0.0925` conditional gain is a
selection artifact on single-digit samples and should not be quoted. The defensible statement
is narrower and still useful: **on 11k-token candidate-list prompts this reasoner cannot finish
reasoning within 8k tokens**, so native thinking does not survive contact with our long-context
task at any practical budget. Raising the cap to 16k would cost ~6 GPU-hours and, with traces
already averaging 94% of the budget, is unlikely to change the conclusion.

**Amazon Beauty is a clean, real loss.** Truncation is mild (189/1024) and every intent drops
both as-scored and conditionally; MACRO `0.0173 → 0.0054`. Complementary reaches exactly
`0.0000` — reasoning talks the model out of the complementary neighbourhood entirely.

**ESCI is the one honest positive.** Truncation is low (44/600), and Exact improves as-scored
(`0.3739 → 0.3891`) with a conditional gain of `+0.0968` on 164 retained rows of 200 — the one
place where the survivor bias is small enough that the gain is probably real. It fits the
pattern from the induced experiment: reasoning helps *precision* intents (pick the right item
from near-misses) and hurts *breadth* intents (Substitute `-0.0165`, Amazon Complementary).

**Net answer to the original question.** Reasoning is not a free win on this task. It costs
wall-clock (~13-20x the decode), it costs format reliability, and the only place it clearly
pays is ESCI Exact — which is also the intent where the raw search query is already a strong
baseline. Nothing here suggests our trained checkpoints are leaving accuracy on the table by
not reasoning.


### MIND (news)

- thinking arm: **native**, max_tokens=8192; traces mean 7729 tok (max 8192), truncated 831/1024, kept `<answer>` 661/1024

| intent | instruct | thinking | Δ | instruct parse | thinking parse | thinking rows kept | instruct (parsed only) | thinking (parsed only) | Δ conditional |
|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.3869 | 0.0120 | -0.3749 | 0.996 | 0.027 | 7/256 | 0.3885 | 0.4444 | +0.0560 |
| exploratory | 0.3575 | 0.1794 | -0.1781 | 0.996 | 0.344 | 88/256 | 0.3589 | 0.5215 | +0.1626 |
| trending | 0.4623 | 0.0971 | -0.3652 | 0.980 | 0.176 | 45/256 | 0.4717 | 0.5517 | +0.0800 |
| zeitgeist | 0.3672 | 0.1040 | -0.2632 | 0.930 | 0.223 | 57/256 | 0.3948 | 0.4664 | +0.0715 |

### Amazon Beauty

- thinking arm: **native**, max_tokens=8192; traces mean 6461 tok (max 8192), truncated 189/1024, kept `<answer>` 934/1024

| intent | instruct | thinking | Δ | instruct parse | thinking parse | thinking rows kept | instruct (parsed only) | thinking (parsed only) | Δ conditional |
|---|---|---|---|---|---|---|---|---|---|
| personalized | 0.0150 | 0.0099 | -0.0051 | 1.000 | 0.790 | 202/256 | 0.0150 | 0.0125 | -0.0025 |
| complementary | 0.0053 | 0.0000 | -0.0053 | 1.000 | 0.880 | 225/256 | 0.0053 | 0.0000 | -0.0053 |
| trending | 0.0041 | 0.0020 | -0.0021 | 1.000 | 0.920 | 236/256 | 0.0041 | 0.0022 | -0.0019 |
| brand_loyalty | 0.0449 | 0.0095 | -0.0354 | 1.000 | 0.700 | 179/256 | 0.0449 | 0.0136 | -0.0313 |

### ESCI (search)

- thinking arm: **native**, max_tokens=8192; traces mean 5361 tok (max 8192), truncated 44/600, kept `<answer>` 573/600

| intent | instruct | thinking | Δ | instruct parse | thinking parse | thinking rows kept | instruct (parsed only) | thinking (parsed only) | Δ conditional |
|---|---|---|---|---|---|---|---|---|---|
| exact | 0.3739 | 0.3891 | +0.0152 | 0.990 | 0.820 | 164/200 | 0.3777 | 0.4745 | +0.0968 |
| substitute | 0.1228 | 0.1031 | -0.0197 | 1.000 | 0.970 | 194/200 | 0.1228 | 0.1063 | -0.0165 |
| complement | 0.1083 | 0.1084 | +0.0001 | 0.990 | 0.990 | 198/200 | 0.1094 | 0.1095 | +0.0001 |
