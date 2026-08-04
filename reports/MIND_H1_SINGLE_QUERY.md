# MIND H1: does decomposition help, or was it just training?

2026-07-27. Replaces the old `single-query 0.371 < multi-intent 0.412` claim, which compared an
**untrained** single query against a **trained** multi-intent policy and therefore confounded
decomposition with training.

## The comparison that isolates decomposition

Both policies GRPO-trained with the same base (Qwen3-4B-Instruct-2507), same reward
(`0.6·NDCG@10 + 0.4·global_rank + 0.01·format`), same context, same 400 steps. Evaluated on 600
shared test impressions, full candidate pool, identical union-of-intent-matched-clicks target.
Multi = v7's four intent queries max-pooled per candidate.

| model | AUC | MRR | nDCG@5 | NDCG@10 |
|---|---|---|---|---|
| trained single-query | 0.5991 | 0.3437 | 0.3340 | 0.3884 |
| trained multi-intent (v7) | 0.6357 | 0.3851 | 0.3700 | **0.4224** |
| **Δ (multi − single)** | +0.0366 | +0.0414 | +0.0360 | **+0.0340** |

Source: `mind_h1_trained_single_vs_v7.md`.

## Why the gap is decomposition and not training

Same 2000-impression test protocol, base vs trained single-query policy:

| single-query policy | NDCG@10 | MRR | Recall@10 | parse | mean words |
|---|---|---|---|---|---|
| base 4B (zero-shot) | 0.3874 | 0.3433 | 0.6230 | 0.992 | 71 |
| GRPO-trained, step 400 | 0.3967 | 0.3530 | 0.6339 | 0.979 | 98 |

**Training the single-query policy buys +0.009.** Decomposition buys +0.034. So the multi-intent
result is not "RL works"; the single-query policy gets the identical RL and stays flat. What the
single-query policy learns instead is to write *longer* queries (71 → 98 words), which is the
pathology below rather than a gain.

Sources: `testset_mind_single_query_base_fixed.md`, `testset_mind_single_query_trained.md`.

## Protocol bug found and fixed (worth knowing before trusting any single-query number)

The trained single-query policy first measured **0.113**, versus 0.410 on its own training
validation. Cause: it learns to write ~100-word queries, and a fraction of those run past the
384-token response budget, so the JSON never closes and the parser returned an empty query — scored
as if the model had generated nothing. 48/64 generations were "empty" in the first diagnostic.

Verified by generating the val rows and the test rows in **one** vLLM instance with identical
sampling: val closed 128/128, test closed 51/64 with 11 hitting the cap. So the checkpoint and the
merge were fine, and the failure was distribution-specific run-on generation.

The eval now reports two columns:
- `strict` — exactly the training reward's parser; an unclosed `<answer>` scores 0.
- `salvaged` — the query text recovered from a truncated generation.

At 2000 rows the trained policy is 0.3967 strict / 0.4045 salvaged (40/2000 hit the cap), so the
choice moves the number by 0.008 and the reported figure is the conservative `strict` one. The
0.113 was entirely an artifact.

**Caveat that remains:** run-on generation is a real property of this trained policy, not only a
measurement issue. Its queries grew 66 → 96 words between steps 200 and 400, i.e. the reward
tolerates content pile-up. A length penalty or a repetition penalty is the obvious next fix, and it
should be applied before the single-query ablation is presented as a tuned baseline — the current
number is a *fair* baseline but not a *maximally tuned* one.
