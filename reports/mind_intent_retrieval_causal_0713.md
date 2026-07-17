# MIND Intent-Specific Causal Retrieval Update

## Problem

The stopped B2 run used one reader-profile writing style for all intents and rewarded one query at time `t0`
against clicks at positions `0-4`. This is temporally invalid for Trending and Zeitgeist: their future source
labels can depend on events that are not visible at `t0`.

The B2 GRPO run was stopped at step 8. It will not be resumed.

## Final Task Definition

| Intent | Retrieval description | Policy input | Reward horizon |
|---|---|---|---|
| Personalized | Stable, repeatedly observed news interests | History + current session | Click positions `0-4` |
| Exploratory | Plausible adjacent or emerging interest | History + current session | Click positions `0-4` |
| Trending | Current trending stories the user may click now | History + session + current Trending context | Click position `0` |
| Zeitgeist | Current burst events/entities the user may click now | History + session + current Zeitgeist context | Click position `0` |

All four tasks use the same Qwen policy and output schema:

```json
<answer>
{"query": "This user may be interested in..."}
</answer>
```

Trending cannot see the Zeitgeist block, and Zeitgeist cannot see the Trending block. Personalized and
Exploratory see neither global dynamic block. Candidate IDs and candidate lists remain reward-only.

## Causal Zeitgeist

The previous Zeitgeist context used full-day article counts and could expose events occurring later on the same
day. It was replaced with an hourly rolling burst calculation:

| Setting | Value |
|---|---:|
| Current burst window | Previous 6 hours, ending before the current hour |
| Baseline window | Earlier available history, up to 24 hours |
| Minimum baseline | 6 hours |
| Burst threshold | `current_count >= max(2, 3 * expected_count)` |
| Target article age | `<24 hours` |
| Non-empty context hours | `132 / 144` |
| Causal Zeitgeist targets | `27,581` |

## Unified Dataset

Train, validation, and test use exactly the same prompt, context cutoff, source labels, horizons, parser, reward,
and frozen retriever. Users are disjoint across all splits.

| Split | Rows | Users | Personalized | Exploratory | Trending | Zeitgeist |
|---|---:|---:|---:|---:|---:|---:|
| Train | 278,504 | 41,992 | 105,318 | 81,780 | 74,509 | 16,897 |
| Validation | 16,123 | 2,477 | 6,121 | 4,684 | 4,321 | 997 |
| Test | 32,330 | 4,951 | 12,145 | 9,532 | 8,661 | 1,992 |

User overlap is zero for train/validation, train/test, and validation/test.

## Prompt Ablation on the Same Fixed 256 Rows

V0-V3 use the same old fixed rows and reward targets, so their differences isolate prompt design. They are not
the final causal evaluation protocol.

| Intent | V0 original semantic | V1 reader profile | V2 intent/shared context | V3 intent/isolated context |
|---|---:|---:|---:|---:|
| Personalized | 0.3329 / 0.3863 | 0.4428 / **0.5191** | **0.4530** / 0.4753 | 0.4362 / 0.5004 |
| Exploratory | 0.2152 / 0.2357 | 0.2640 / 0.3685 | **0.3082 / 0.3724** | 0.2947 / 0.3385 |
| Trending | 0.3215 / 0.3950 | 0.3469 / 0.4412 | 0.3945 / **0.4912** | **0.4086** / 0.4671 |
| Zeitgeist | 0.3498 / 0.3841 | 0.3942 / 0.4375 | 0.3779 / **0.5078** | **0.4091** / 0.4688 |
| Overall | 0.3048 / 0.3503 | 0.3620 / 0.4416 | 0.3834 / **0.4617** | **0.3871** / 0.4437 |

Takeaway: direct interest prediction improves overall NDCG by `+0.0252` over profile writing. Isolating dynamic
context gives the best overall NDCG and prevents intent contamination, even when Recall@5 is not always higher.

## Target-Protocol Evolution

V4 and V5 use new source-balanced samples and dynamic-intent position-0 targets, so they must not be compared
numerically with V0-V3 as a prompt-only ablation. V5 changes only Zeitgeist from daily full-day statistics to the
final hourly causal context and labels. Both rows use greedy decoding to isolate the target-protocol change.

| Intent | V4 position-0 + daily Zeitgeist NDCG / R@5 | V5 position-0 + hourly causal Zeitgeist NDCG / R@5 |
|---|---:|---:|
| Personalized | 0.4276 / 0.4930 | 0.4277 / 0.4930 |
| Exploratory | 0.2991 / 0.3477 | 0.2991 / 0.3477 |
| Trending | 0.4364 / 0.5469 | 0.4364 / 0.5469 |
| Zeitgeist | **0.4185 / 0.5625** | 0.4099 / 0.4688 |
| Overall | **0.3954 / 0.4875** | 0.3933 / 0.4641 |

The lower V5 Zeitgeist Recall@5 is expected after removing full-day leakage; V5 is the valid baseline.

## Final Hourly-Causal Qwen Zero-Shot Baseline

The primary baseline uses one sampled output per row with Qwen's recommended non-thinking decoding:
`temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0`, fixed seed `20260713`. The final fixed set contains
64 rows per intent from the unified causal validation data.

| Intent | NDCG@10 | Recall@5 | Recall@10 | Semantic reward | Parse success | Avg. query tokens |
|---|---:|---:|---:|---:|---:|---:|
| Personalized | **0.4365** | 0.5078 | 0.6745 | **0.3443** | 1.000 | 139.5 |
| Exploratory | 0.2702 | 0.3542 | 0.4557 | 0.1962 | 1.000 | 131.0 |
| Trending | 0.4208 | **0.5469** | **0.6875** | 0.2944 | 1.000 | 159.5 |
| Zeitgeist | 0.4129 | 0.5156 | 0.6250 | 0.3369 | 1.000 | 152.3 |
| Overall | 0.3851 | 0.4811 | 0.6107 | 0.2929 | 1.000 | 145.6 |

The sampled baseline has a `1.56%` too-short rate and no over-length queries. This is a format-reward issue for
GRPO, not a parsing failure.

### Decoding Diagnostic

| Decoding | NDCG@10 | Recall@5 | Recall@10 | Parse success |
|---|---:|---:|---:|---:|
| Recommended sampling, `n=1` (primary) | 0.3851 | **0.4811** | 0.6107 | 1.000 |
| Greedy, `n=1` (diagnostic) | **0.3933** | 0.4641 | **0.6276** | 1.000 |

Sampling improves top-5 coverage but makes rank placement slightly less stable. Online validation will use one
sample per row with the fixed recommended parameters and seed; training rollouts remain `n=4`.

## Zeitgeist Output Example

```json
<answer>
{"query": "This user may be interested in current developments surrounding the Dallas Cowboys, Minnesota Vikings, and Miami Dolphins given their high burst activity in the past six hours. Specific attention should be given to coverage of the NFL matchups involving the Green Bay Packers, Indianapolis Colts, and Carolina Panthers, particularly in the context of Sunday night football broadcasts on NBC Sunday Night Football. Entities such as Cassius Winston, Ryan Fitzpatrick, and the Republican Party are also relevant due to their recent surge in coverage. The user's prior interest in Minnesota-related stories, including the Minnesota Golden Gophers and local weather impacts on player decisions, suggests a continued focus on regional sports dynamics, especially in the Twin Cities area. Additionally, the user's engagement with NFL quarterback rankings and team performance trends indicates a strong interest in real-time competitive developments and player-specific narratives."}
</answer>
```

## Decision

Use `data/processed/mind_semantic_grpo_intent_retrieval_causal` for the next GRPO run. Do not train on the B2,
shared-context, or daily-Zeitgeist variants.
