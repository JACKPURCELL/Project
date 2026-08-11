# Lifting the weak intents without touching prompts or training

**Constraints honored:** generation prompts unchanged (they are the midterm checkpoint), nothing
trained, everything established zero-shot first. The lever is entirely on the retrieval side and runs
*after* the policy writes its query, so it composes with the existing checkpoints.

## The idea

The weak intents share one shape: generation ties or loses to the signal it replaced.

| | no-generation signal | ours (trained) | gain |
|---|---|---|---|
| ESCI Exact | raw search query `0.5272` | `0.5287` | +0.002 |
| ESCI Substitute | raw search query `0.1463` | `0.1455` | −0.001 |
| MIND Personalized | base zero-shot `0.4220` | `0.4040` | **−0.018** |

In each case the displaced signal is still sitting in the model's own input at inference — the raw
search query, or the click history. So stop choosing: embed both and score candidates against a
blend. Sweep `s = α·sim(generated) + (1−α)·sim(context)`, plus RRF and max-pool. `α=1` is the current
system and `α=0` is no generation, so both endpoints are built-in controls.

Auxiliary signal is intent-specific, mirroring what each intent's objective says to attend to
(MIND Personalized → click history + session; ESCI → the raw query; Amazon Personalized → purchase
history; etc.).

**Endpoint validation.** `α=1` reproduces every published zero-shot row — ESCI Exact `0.3965` vs
`0.3978`, MIND Personalized `0.4216` vs `0.4220`, Amazon MACRO `0.0221` vs `0.022` — and `α=0`
reproduces the raw-query row (`0.5285` vs `0.5272`). The trained runs likewise reproduce their rows
(ESCI `0.2649` vs `0.2644`, MIND `0.4394` vs `0.438`, Amazon `0.0385` vs `0.039`). The harness is
therefore anchored at both ends of every sweep.

**Selection is held out.** Picking the best α on the rows you then report is test-set selection. Every
number below chooses the variant on one half and scores it on the other (2-fold, averaged). The
untuned endpoints are unaffected.

## Result 1 — zero-shot: fusion buys most of what training buys, for free

MACRO NDCG@10, base `Qwen3-4B-Instruct-2507`, no training:

| dataset | generation alone | context alone | **fusion (held-out)** | Δ vs generation | published *trained* |
|---|---|---|---|---|---|
| **ESCI** | 0.2054 | 0.2531 | **0.2616** | **+0.0562** | 0.2644 |
| **MIND** | 0.4043 | 0.4186 | **0.4469** | **+0.0426** | 0.438 |
| **Amazon** | 0.0222 | 0.0161 | **0.0232** | +0.0010 | 0.039 |

On ESCI a zero-shot policy plus retrieval fusion reaches `0.2616` against the GRPO-trained `0.2644` —
**99% of the training gain at zero training cost.** On MIND it reaches `0.4469` against trained
`0.438`, though see the contamination caveat before reading MIND's macro.

Per weak intent, zero-shot:

| intent | generation alone | **fusion** | Δ | vs *trained* |
|---|---|---|---|---|
| ESCI Exact | 0.3971 | **0.5336** | **+0.1365** | 0.5287 |
| ESCI Substitute | 0.1296 | **0.1471** | +0.0175 | 0.1455 |
| ESCI Complement | 0.0895 | **0.1041** | +0.0146 | 0.1188 |
| MIND Personalized | 0.4221 | **0.4407** | +0.0186 | 0.4040 |

**MIND Personalized is the cleanest win.** `0.4407` beats the zero-shot base (`0.4221`), the trained
policy (`0.4040`) and trained+fusion (`0.4251`). The intent where training actively hurt is fixed
without training, by keeping the click history in the scoring instead of letting a 64-word rewrite
displace it.

## Result 2 — on trained checkpoints, fusion mostly stops paying

| dataset | trained generation | **trained + fusion** | Δ |
|---|---|---|---|
| **ESCI** | 0.2649 | 0.2663 | +0.0014 |
| **MIND** | 0.4394 | **0.4543** | **+0.0149** |
| **Amazon** | 0.0385 | 0.0362 | −0.0024 |

This is the informative half. On ESCI, fusion and training are **substitutes, not complements**: both
land at ≈`0.265`, and applying fusion on top of training adds `+0.001`. That is consistent with what
the report already says ESCI training learns — selective copy-or-expand — which is exactly what a
blend with the raw query does mechanically. Training buys it; fusion buys it for free; doing both
buys it once.

MIND is the exception: fusion still adds `+0.0149` on top of training, and `+0.0157` on Personalized,
because there the trained policy is actively *worse* than its own input signal and fusion restores it.

Amazon gets nothing anywhere. Its auxiliary text (purchase history, trending list) is a weak query
against a 44k catalog — context-alone scores `0.0161` — so there is little to fuse with.

## What must be discounted

**MIND Trending is contaminated and its numbers should not be quoted.** The target's headline appears
*verbatim* inside its `[TRENDING CONTEXT]` block in **79.3%** of rows (`reports/fusion/leakage_mind.md`).
That is a tautology of the intent's definition — Trending means "the target is in the last hour's
top-5% clicked pool", and that block is that pool — not a temporal leak, since the block is genuinely
available at inference. But it means Trending's context-only column measures "the answer is written in
the prompt". Its apparent `+0.0608` is an artifact.

Verbatim contamination elsewhere is low: MIND Personalized 3.3%, Exploratory 0.7%, Zeitgeist 0.0%;
Amazon 0.0–2.0%. MIND Exploratory is definitionally *category*-aligned with its session block even
though verbatim overlap is 0.7%, so treat it as suggestive rather than clean.

Excluding Trending, MIND's clean three-intent macro is zero-shot `0.3863 → 0.4229` (+0.037) and
trained `0.4244 → 0.4331` (+0.009).

## A bug worth recording

The first version of these tables was wrong and inflated. `ranks_of` compared with a strict `>`, so a
row whose generation failed to parse — an all-zero similarity vector — had every positive tie at rank
1 and scored NDCG **1.4** instead of 0. That lifted pure-generation ESCI Exact from `0.397` to `0.462`,
larger than the effect being measured, and it was caught only because the `α=1` endpoint failed to
reproduce the published row. Ranking is now pessimistic on ties (`#greater + #equal`), which is
identical to the old formula when there are no ties and sends degenerate rows to rank N.

The lesson generalizes: every sweep here is anchored by endpoints that must reproduce a known number,
and that is what caught it.

## Suggested next steps

1. **Take ESCI's zero-shot fusion result seriously as a baseline claim** — "no training needed to match
   our trained ESCI number" is a strong statement and also a threat to the current framing, so it
   should be measured on the val split before it goes in the paper.
2. **MIND Personalized: adopt fusion at α≈0.5** for the trained model (+0.016) or investigate why
   training degrades this intent, since zero-shot+fusion (`0.4407`) beats every trained configuration.
3. **Re-run the MIND Trending intent with a leakage-free context** (e.g. trending *categories* rather
   than headlines) before any Trending claim is made.
4. Amazon needs a different lever; retrieval fusion is exhausted there.

Reproduce: `scripts/explore_fusion_{esci,mind,amazon}.py` (query caches in `reports/fusion/*.jsonl`
mean sweeps re-run without a GPU), `scripts/check_aux_leakage.py`, core logic in `src/fusion_lab.py`.
