# Retrieval-side fusion — one pager

> No prompt changes, no training. The only thing that changes is **how candidates are scored after generation**:
> `score(item) = α · cos(item, generated query) + (1−α) · cos(item, original input)`
> `α=1` is today's system, `α=0` is no generation at all. Both endpoints reproduce the published numbers, so the harness is anchored.

---

## 1. The strongest single result: Personalized's training regression is fixed

Personalized is the only intent in the project that gets **worse** after training.

| MIND Personalized | NDCG@10 | |
|---|---|---|
| Base zero-shot | 0.4220 | the bar training has to clear |
| **Ours, trained** | **0.4040** | **training made it worse, −0.018** |
| **Trained + α=0.5** | **0.4285** | **regression fixed, back above base** |
| Zero-shot + α=0.5 | **0.4407** | highest of any configuration |

**Zero cost, zero training, not one word of the prompt changed.**

---

## 2. But only MIND is worth it — do not turn this on for all three

Applying α=0.5 on top of the **already-trained** checkpoints:

| | no fusion | α=0.5 | Δ |
|---|---|---|---|
| **MIND** (contaminated intent excluded) | 0.4244 | **0.4341** | **+0.0097** |
| ESCI | 0.2649 | 0.2634 | −0.0015 |
| Amazon | 0.0386 | 0.0354 | −0.0032 |

The reason is **whether the identity path can be copied**:

| | what the original signal is | can the model copy it? | does fusion still help after training? |
|---|---|---|---|
| ESCI | `4 wheel go kart` — already a valid query | ✅ copies it verbatim | ❌ +0.001 |
| MIND | 100 history headlines — not a query, a list | ❌ must select / summarize | ✅ +0.010 |

ESCI's training already learned *when to copy the original query back*, which makes the skip connection redundant. MIND's history **cannot be copied**, training never fully learns it, so fusion still has room. (`cos(generated, history) = 0.51` confirms the model is not merely restating history.)

---

## 3. That +0.0097 is a hedge, not a lift

Bucketed by how well the generated query scored **on its own** (MIND, 1536 rows):

| generation's own result | n | Δ after fusion |
|---|---|---|
| fell outside top-10 | 493 | **+0.053** ← rescued |
| ranked 2–8 | 622 | +0.010 |
| **already ranked 1st** | 342 | **−0.058** ← knocked off |

337 rows improve (+0.20) / 261 rows get worse (−0.20) — **near-symmetric magnitudes** — and 61% are unchanged.
The MACRO number hides all of this.

---

## 4. Key insight: this is a **selection** problem, not a **blending** problem

Per row, which approach can reach that row's best score (dropping the 578 rows where nothing matters because neither signal hits; 958 remain — ties allowed, so the first two rows overlap on 13):

| approach that reaches this row's optimum | rows | share |
|---|---|---|
| **pure generation (α=1) suffices** | **458** | **47.8%** |
| pure history (α=0) suffices | 367 | 38.3% |
| **neither endpoint suffices — real interpolation needed** | **146** | **15.2%** |

Mutually exclusive split: generation-only optimal 445 / history-only optimal 354 / tied 13.

| ceiling | NDCG@10 | gain |
|---|---|---|
| generation only (today) | 0.4242 | — |
| **per-row pick one of the two (pure routing, no blending)** | **0.5053** | **+0.0810** |
| per-row optimal α (true blending) | 0.5182 | +0.0940 |

> **Pure "pick one" captures 86% of the ceiling (+0.0810 of +0.0940). Only 146 rows genuinely need interpolation — 15.2% of live rows, 9.5% of all 1536.**

**This means α should not live at inference time.** A selection decision **is expressible by a single query** — the model only has to learn "this time write the history content in / this time trust my own read," which captures that 86% with no α, no second vector, and no architecture change. The remaining 14% is true interpolation that no single text query can express; giving it up is a fair price.

**ESCI is the proof this path works**: it learned to copy, and α became redundant. What MIND has to learn is not *copying* but *selecting*.

---

## 5. Proposal: make α a training signal, not an inference component

The reward **still uses only the generated query's own retrieval score**; the identity path enters solely through the advantage **baseline**:

```
r_i    = NDCG(query of rollout i)          ← determined 100% by that rollout
r_ref  = NDCG(history vector)              ← free reference, computed once per prompt, cacheable
A_i    = (r_i − mean(r_1..r_G, r_ref)) / std(...)   ← r_ref only shifts the baseline, no gradient
```

Why this shape:

- **Nothing is added at inference** — one query, one retrieval, architecture unchanged.
- **The gradient is not diluted** — `r_i` is still fully determined by rollout `i`. This is the key advantage over "use the fused score as the reward": there, at α=0.5 the policy controls only half the score and inter-rollout differences get compressed — and the Amazon single-query run collapsed precisely because the reward signal could not hold up.
- **Within-group differences are untouched**: `A_i − A_j = (r_i − r_j)/std`; adding a baseline is only a shift. Combined with the global-rank dense term (§3.4), even when the whole group misses top-10 their global ranks still differ, so `std > 0` and the ordering signal is alive. (Vanilla GRPO with all rewards equal gives `std=0` → `A_i=0` → **no gradient at all**.)

### 5.1 Its failure mode: when the reference beats the whole group, the gradient has **no direction**

If `r_ref` is best, every `A_i` is negative → the gradient pushes **all sampled actions down together**, moving probability mass to actions that were not sampled. That is not "go this way," it is "don't stay here" — **blind exploration**. A persistently all-negative advantage destabilizes; the Amazon single-query collapse (format reward 0.977 → 0.109) is this failure family.

**And it is not rare**: on MIND, rows where only history is optimal are 354/1536 ≈ **23%** (greedy measurement, so an upper bound; with G sampled rollouts the real rate is lower).

### 5.2 The fix: promote the reference from **baseline** to **imitation target**

When the reference wins we know more than "you all failed" — **we know what the better answer looks like**. So add a directed term:

```
only when r_ref beats the whole group:   L_imitate = −λ · log π(reference text | prompt)
```

This is self-imitation / RAFT: **when the policy fails, imitate the known-good solution**, which says "write more like this" instead of "don't stay here." Three requirements: trigger only when the reference wins (otherwise the policy degenerates into echoing its input); keep λ small with warmup (an off-policy term will fight GRPO if weighted heavily); and **the imitation target must be a well-formed query**.

### 5.3 That third requirement is exactly where the profile belongs

MIND's reference text is **100 concatenated raw headlines** — imitating it directly would teach bad format. But `data/processed/user_profiles.parquet` already contains `profile_summary` (18 words) and `profile_nl` (68 words), which **are fluent natural-language descriptions** of the same kind as the target query, and can serve as the imitation target directly.

> **The profile's right use is not "shorten the prompt"** — context length was tested and is not the bottleneck (`corr(history length, fusion gain) = −0.017`) — **it is to turn the identity path into something that can be imitated.**

This also explains why ESCI needs none of this: its reference, `4 wheel go kart`, is already a valid query, the model can copy it, and training learned that by itself. **What MIND lacks is a copyable version of its signal — and that is what the profile is.** Coverage today is only 17.6% of test rows, so this path requires generating the rest first.

### 5.4 Recommended sequencing

`+0.0810` is an **oracle ceiling** (chosen with the answer). A real policy has to judge from the input alone whether its own generation is trustworthy this time.

First validate that this judgment is **learnable at all** with a small external gate (features: parse success, `cos(generated, history)`, query length, top1−top2 score margin; no GPU, no training). **If it can't be learned, retraining is pointless. If it can, fold the ability into the policy** with the §5 baseline plus the §5.2 imitation term.

---

## Decisions needed

1. Ship α=0.5 on MIND for the free `+0.0097`? Cost: it breaks roughly 1 in 6 rows that were already ranked 1st — a product trade-off, not a technical one.
2. Fund the path: gate validation → baseline retraining?

---

*⚠️ Two caveats to state proactively: ① MIND Trending's numbers are unusable — the target headline appears verbatim in its context in 79% of rows, a tautology of how the intent is defined. With the contamination included, zero-shot fusion `0.4469` appears to beat trained `0.4394`; excluded, it is `0.4078` vs `0.4244` and **training wins**. ② "Zero training matches trained" holds only on ESCI, which is the one task whose input is already a query; on both recommendation tasks training wins decisively.*

*Full tables, derivations, leakage checks and repro commands are in `REPORT_zh.md`. No model was trained in this work — all runs use the three existing July midterm checkpoints.*
