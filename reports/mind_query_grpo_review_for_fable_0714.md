# Review Packet: Multi-Intent Query Generation with Direct GRPO

## Purpose

This document is a self-contained review packet for an external research model. It records the main formulations
we tried, the prompts and rewards that materially changed behavior, comparable results, known confounds, and the
questions that remain open.

The current goal is not to make an LLM rerank a visible candidate list. The policy must generate internal
retrieval representations from user history and causal context. Candidate news remains hidden from the policy and
is used only by a frozen retriever to calculate reward and evaluation metrics.

## Research Question

Can a small instruct model learn, through direct retrieval reward and without SFT warmup, to generate four
different internal news-retrieval descriptions?

| Intent | Intended signal |
|---|---|
| Personalized | Stable interests repeatedly supported by long-term history |
| Exploratory | A plausible adjacent or emerging interest beyond the dominant history |
| Trending | A currently trending story relevant to the user |
| Zeitgeist | A currently bursting event or entity relevant to the user |

The final system calls the same policy four times, once per explicit intent. Training is also source-factorized:
one trajectory contains one intent and receives only that intent's reward. The four queries are combined only by
the downstream system and evaluation.

## Non-Negotiable Constraints

- The policy is a query generator, not a direct reranker.
- The policy does not see target news, candidate IDs, or the candidate list.
- Retrieval and reward are restricted to each hidden MIND impression pool in the current branch.
- No target-aware teacher query is used for current GRPO training.
- The current policy starts directly from `Qwen/Qwen3-4B-Instruct-2507`, no-think, without SFT warmup.
- The current retriever is frozen `Qwen/Qwen3-Embedding-4B` cosine retrieval.

## Experiment Timeline

| Stage | Method | Main result | Why we changed it |
|---|---|---|---|
| 1 | Target-aware teacher queries + SFT | SFT loss fell from `9.1` to `1.28`, but retrieval stayed close to base | The teacher saw future clicks; the student learned output style rather than the input-to-future-click relation |
| 2 | Joint four-intent Boolean/entity queries + BM25 on MIND | Format became stable, but 400-step reward/recall had no clear upward trend | Joint output and next-click retrieval produced weak credit; lexical queries were short and source collapse remained possible |
| 3 | Rec-R1-aligned Amazon Beauty + Lucene BM25 | Local best checkpoints improved, then regressed | One target among 43,982 products made reward sparse and unstable |
| 4 | Amazon component-level entity credit | Auxiliary component reward improved locally, but full-query retrieval collapsed late | Component deletion and entity stuffing became reward shortcuts |
| 5 | Larger-model/OPD feasibility | Sonnet was modestly better; larger Qwen models were not | Unfiltered distillation would copy teacher regressions; model size alone did not improve queries |
| 6 | MIND impression retrieval + dense natural-language descriptions | Fixed-256 macro NDCG@10 rose from `0.3059` to `0.3796` | First clear direct-GRPO proof of concept, but prompt/context were not fully causal |
| 7 | Intent-specific prompt + causal Trending/Zeitgeist context | Common-test NDCG@10 `0.3757` at step 350 | More valid task definition, but natural intent imbalance and semantic reward remained |
| 8 | Balanced intents + rank-percentile reward | Common-test NDCG@10 `0.3947` at step 375 | Current best, but Personalized regressed and several variables changed together |

## Attempt 1: Target-Aware Teacher SFT

### Method

Teacher queries were generated from the actual next-five clicked news. The SFT student saw only profile/context
and was trained with standard next-token cross-entropy to imitate those outputs.

### Result Under the Old Next-5 Protocol

Values are Recall@1 / Recall@5. These numbers use an older protocol and are not comparable with the current dense
MIND test.

| Intent | Base zero-shot | SFT | Target-aware teacher |
|---|---:|---:|---:|
| Personalized | 0.168 / 0.448 | 0.184 / 0.474 | **0.512 / 0.675** |
| Exploratory | 0.090 / 0.329 | 0.092 / 0.369 | **0.767 / 0.819** |
| Trending | 0.133 / 0.443 | 0.154 / 0.438 | **0.600 / 0.752** |
| Zeitgeist | 0.259 / 0.510 | 0.259 / 0.510 | **0.834 / 0.919** |

### Problem

The teacher is a ceiling only when evaluated against the same future clicks it saw while writing the query. Its
large score does not show that future intent is predictable from policy input. SFT approximately matched base
despite a large loss decrease, motivating direct RL from the base instruct model.

## Attempt 2: Joint Entity Queries with BM25

### Prompt Form

The policy generated all four source queries in one flat JSON response. It was told that queries were internal,
not user-facing, and should contain categories, entities, events, aliases, and Boolean groups.

```text
Good:
("NBA" OR "Lakers" OR "LeBron James" OR "Anthony Davis")
AND ("playoffs" OR "trade rumors" OR "injury update" OR "season preview")

Bad:
The user is interested in basketball news.
```

```json
{
  "Personalized": "...",
  "Exploratory": "...",
  "Trending": "...",
  "Zeitgeist": "..."
}
```

### Reward

```text
R = NDCG@5 + 0.1 * format_reward + 0.1 * cross_source_reward
```

The cross-source term penalized identical queries. Retrieval was BM25 because the query format was lexical.

### Result

The no-think BM25 GRPO run reached step 400. Its final logged validation values were:

| Metric | Value |
|---|---:|
| Total score | 0.6259 |
| Retrieval reward | 0.4259 |
| Union recall | 0.4624 |
| Parse success | 1.0000 |
| Average query length | 18.22 tokens |

The total score includes auxiliary bonuses and is not comparable with later NDCG-only values. The reward and
per-intent recall curves did not show a convincing upward trend.

### Problem

One joint response coupled four intents into one trajectory-level outcome. Exact source-specific attribution was
weak, while format reward saturated rapidly. The very short entity queries also encouraged lexical matching
rather than a richer specification of target-news relevance.

## Attempts 3-4: Amazon Beauty and Component Credit

### Rec-R1-Aligned Setup

```text
latest 10 purchased item titles
-> one internal query
-> Pyserini/Lucene BM25 over 43,982 products
-> next purchased item
```

The split contained 96,778 train, 3,538 validation, and 1,538 test sequences. Reward depth was expanded to
NDCG@1000 to reduce all-zero rollout groups; evaluation reported Recall/NDCG at 10 and 50.

| Experiment | Step 0 NDCG@50 | Best NDCG@50 | Best step | Final NDCG@50 | Best Recall@50 | Final Recall@50 |
|---|---:|---:|---:|---:|---:|---:|
| Lucene metadata + original prompt | 0.00488 | 0.01643 | 150 | 0.00768 | 0.05633 | 0.02378 |
| Lucene metadata + concise prompt | **0.01216** | **0.01857** | 200 | **0.00962** | **0.06069** | **0.02921** |

The model found locally better queries, but the best checkpoints occurred mid-training and later regressed.
Approximately 93.9% of validation targets remained outside top 50.

### Component Credit

Boolean queries were split into at most eight components. Each component was retrieved independently, and a
bounded auxiliary reward was added:

```text
R = full_query_NDCG + lambda_format * format_reward
    + lambda_component * positive_component_NDCG
```

| Experiment | Step 0 NDCG@50 | Best NDCG@50 | Best step | Final NDCG@50 | Final parse |
|---|---:|---:|---:|---:|---:|
| Component v2: noise shaping | 0.01225 | 0.01598 | 125 | 0.00189 | 0.854 |
| Component v3: positive-only | **0.01234** | **0.01702** | 150 | **0.00919** | 0.500 |

### Problem

Penalizing zero-reward components encouraged deletion and shorter queries. Positive-only component credit
encouraged entity stuffing. Better component reward did not imply better full-query retrieval. More generally,
one exact product among 43,982 items remained too sparse for stable GRPO with four rollouts.

## Attempt 5: OPD Teacher Qualification

Five models were tested on the same 100 MIND impression examples with frozen BM25 evaluation. Qwen3-4B used
bare-query salvage because many outputs contained a useful query in an invalid JSON wrapper.

| Model | Parse success | NDCG@5 | Recall@5 |
|---|---:|---:|---:|
| Claude Sonnet 4.6, strict | 0.99 | **0.2833** | **0.4342** |
| Qwen3-4B, salvaged | 0.96 | 0.2608 | 0.3717 |
| Qwen3-30B-A3B | 0.96 | 0.2461 | 0.3808 |
| Qwen3.5-4B | 0.89 | 0.2406 | 0.3517 |
| Qwen3.6-35B-A3B | 0.95 | 0.2295 | 0.3525 |

Sonnet's mean advantage over salvaged Qwen3-4B was only `+0.0225` NDCG@5. Larger Qwen models were not stronger
teachers. The resulting OPD proposal was therefore filtered distillation: retain only examples for which a
teacher rewrite has demonstrably higher frozen-retriever reward. This has not yet been trained.

## Current Formulation: MIND Dense Retrieval

### Data and Targets

| Item | Current value |
|---|---|
| Underlying causal train set | 278,504 `(moment, intent)` rows |
| Current V2 training manifest | 25,600 rows, 6,400 per intent, no replacement |
| Training batch | 64 prompts: exactly 16 per intent |
| Rollouts | `n=4` per prompt |
| Common held-out test | 256 rows: 64 per intent |
| P/E target horizon | Intent-matched clicks at positions 0-4 |
| T/Z target horizon | Current click at position 0 |
| Candidate pool | Hidden current/future MIND impression associated with each target block |
| News representation | Category, subcategory, title, abstract, and entity labels |
| Retriever | Frozen normalized Qwen3-Embedding-4B news embeddings + cosine similarity |

Trending receives only pre-impression Trending context. Zeitgeist receives only a six-hour rolling burst context
ending before the current hour. Personalized and Exploratory receive neither dynamic context block. Train,
validation, and test users are disjoint.

### Current Prompt

Each trajectory uses one of four system prompts:

```text
Personalized:
You predict the news content a user is likely to click because it matches their stable interests.

Exploratory:
You predict adjacent or emerging news interests a user could plausibly click beyond their dominant history.

Trending:
You predict which news from the currently available trending context a user is likely to click now.

Zeitgeist:
You predict which currently bursting events or entities a user is likely to click now.
```

Every system prompt then states:

```text
Write an internal natural-language retrieval description. A frozen dense embedding retriever compares it with
candidate news titles, abstracts, categories, and entities. The text is not user-facing. Return only a valid JSON
object inside <answer> tags.
```

The user prompt is:

```text
Generate one intent-specific internal retrieval description.

[INTENT]
{intent}

[INTENT OBJECTIVE]
{intent-specific objective}

[LONG-TERM CLICK HISTORY]
Older clicked articles, excluding the current session.
{history with category, subcategory, title, abstract, and entities}

[CURRENT SESSION]
The most recent clicks before the current impression. The current clicked target is not included.
{session history with the same news fields}

[{TRENDING CONTEXT | ZEITGEIST CONTEXT}]
{included only for its matching dynamic intent}

[INTENT-SPECIFIC RETRIEVAL REQUIREMENTS]
- Write 100-250 tokens as one coherent natural-language paragraph.
- State what news this user may be interested in under the specified intent.
- Keep concrete retrievable content dense: topics, entities, events, locations, organizations, and reporting angles.
- Ground every detail in the supplied input or a close semantic implication.
- Prefer direct wording such as "This user may be interested in..." over abstract psychological interpretation.
- Do not use percentage sections, bullet lists, Boolean syntax, keyword lists, candidate IDs, explanations,
  rationales, unsupported specifics, or a fixed content template.

[OUTPUT]
Return exactly:
<answer>
{"query": "your intent-specific natural-language retrieval description"}
</answer>
```

Intent objectives:

| Intent | Objective |
|---|---|
| Personalized | Describe recurring topics, entities, event types, and reporting angles. Use the session only to refine stable interests. |
| Exploratory | Describe a concrete adjacent or emerging direction grounded in weaker signals, the session, or a semantic bridge. Do not repeat the dominant history. |
| Trending | Select specific currently trending stories and entities relevant to demonstrated interests. Do not summarize every trend. |
| Zeitgeist | Select specific burst events and entities relevant to demonstrated interests. Emphasize timely coverage and likely follow-ups. |

### Reward V1: Semantic Margin

```text
R = NDCG@10 + 0.1 * semantic_reward + 0.02 * format_reward

semantic_reward = sigmoid((sim_positive - sim_top_hard_negatives) / temperature)
```

The semantic term gave dense feedback below top 10 but could reward broad descriptions close to many news
articles. V3 and intent-causal V1 used this reward.

### Reward V2: Rank Percentile

```text
valid:   R = NDCG@10 + 0.1 * rank_percentile
invalid: R = 0

rank_percentile = 1 - (target_rank - 1) / (candidate_pool_size - 1)
```

V2 disables semantic and separate format bonuses. Parse failure gates the entire reward to zero. It also disables
GRPO group-standard-deviation normalization to avoid amplifying tiny within-group differences.

## Current Results

### Initial Dense-Retrieval Proof of Concept

This uses the original fixed validation-256 and must not be numerically compared with the later causal test-256.

| Metric | Qwen base | Original semantic V3 step 375 | Change |
|---|---:|---:|---:|
| Macro NDCG@10 | 0.3059 | **0.3796** | +0.0737 |
| Recall@5 | 0.3577 | **0.4543** | +0.0966 |
| Recall@10 | 0.5460 | **0.6081** | +0.0621 |

The 20-step mean training reward rose from approximately `0.378` to `0.441`. This was the first convincing
evidence that direct GRPO could improve hidden-candidate query retrieval without SFT.

### Unified Common Test-256

All rows below are greedily decoded and rescored with the current causal targets, candidate pools, parser, and
frozen dense retriever. Each trained policy retains the prompt style used during its own training.

| Version / checkpoint | Main change | NDCG@10 | Recall@5 | Recall@10 | Parse |
|---|---|---:|---:|---:|---:|
| Original semantic V3 step 375 | Shared semantic prompt/context | 0.3776 | 0.4572 | 0.6258 | 1.0000 |
| Intent-causal V1 step 350 | Separate intent prompts + causal context | 0.3757 | 0.4520 | 0.6193 | 1.0000 |
| Balanced-reward V2 step 125 | Balanced data + rank reward, validation-selected | 0.3836 | 0.4659 | 0.6370 | 0.9922 |
| **Balanced-reward V2 step 375** | Same V2 run, final checkpoint | **0.3947** | **0.4844** | 0.6470 | **1.0000** |
| Claude Sonnet 4.6 | Same prompt/protocol, external reference | 0.3904 | 0.4774 | **0.6719** | 1.0000 |

### Per-Intent Common-Test Result

Values are NDCG@10 / Recall@5.

| Version / checkpoint | Personalized | Exploratory | Trending | Zeitgeist |
|---|---:|---:|---:|---:|
| Original V3 step 375 | **0.3240 / 0.3888** | 0.2621 / 0.3151 | 0.4474 / 0.5469 | 0.4771 / 0.5781 |
| Intent-causal V1 step 350 | 0.3209 / 0.3289 | 0.2423 / 0.3073 | 0.4507 / 0.5469 | 0.4890 / **0.6250** |
| Balanced V2 step 125 | 0.3150 / 0.3505 | 0.2720 / 0.3568 | 0.4860 / 0.6094 | 0.4616 / 0.5469 |
| Balanced V2 step 375 | 0.2943 / 0.3544 | **0.3073 / 0.3958** | **0.4867 / 0.6250** | **0.4906** / 0.5625 |
| Claude Sonnet 4.6 | 0.3306 / 0.3641 | 0.2606 / 0.2799 | 0.4942 / **0.6562** | 0.4760 / 0.6094 |

V2 improves macro metrics and is strongest on Exploratory NDCG and Zeitgeist NDCG, but Personalized NDCG falls
from `0.3240` in V3 to `0.2943`. Sonnet does not dominate overall: it is better on Personalized and Trending,
while V2 is better on Exploratory and Zeitgeist NDCG.

## Known Problems and Confounds

### 1. V2 Is Not a Clean Reward Ablation

V2 changed the reward, training-row distribution, batch intent balance, sample order, and GRPO advantage
normalization at the same time. Its improvement cannot currently be attributed specifically to rank percentile.

### 2. Intent Difficulty Is Uneven

Trending and Zeitgeist receive an external context that often contains the clicked story's topic or entity.
Personalized and Exploratory must infer future clicks only from user behavior. Their reward distributions and
Bayes ceilings are therefore different, even when batches contain equal row counts.

### 3. Personalized Regressed

Balancing intents prevents Zeitgeist under-sampling and improves macro performance, but the shared policy may be
trading Personalized quality for the other intents. Equal counts do not guarantee equal gradient scale or equal
task difficulty.

### 4. The Retriever Is Semantic, Not Recommendation-Trained

Qwen3-Embedding-4B understands news text but has not learned user-news click compatibility from MIND
interactions. It rewards textual similarity between a generated description and news documents. A query can be
reasonable for the user yet fail retrieval, or retrieve semantically related news that the user would not click.

### 5. Query Length May Dilute the Embedding

The prompt requests 100-250 tokens. Outputs average about 139 tokens. Longer descriptions can include multiple
weak interests and copy many context entities, moving the single query embedding away from the most relevant
target. Some successful examples still contain unrelated context items.

### 6. Reward Geometry Remains Awkward

NDCG@10 is zero below rank 10. Rank percentile is dense but largely duplicates rank and may reward small movement
far below the useful cutoff. The sum has a discontinuity at rank 10 and does not explain which phrase in a long
query improved the result.

### 7. Within-Group GRPO Signal May Be Small

Training uses four sampled responses per prompt. If all four descriptions are semantically similar, their ranks
and rewards are nearly identical. Disabling standard-deviation normalization avoids numerical amplification but
does not create missing preference signal.

### 8. Factorized Training Does Not Directly Enforce Four-Intent Diversity

Each trajectory sees only one intent. The policy is shared, but no current trajectory-level objective compares
the four outputs for the same user moment. Source collapse should be measured on reconstructed four-query groups;
it is not captured by per-row NDCG alone.

### 9. Current Evaluation Is Small

The common test contains only 64 rows per intent. We do not yet report bootstrap confidence intervals. Differences
such as V2 versus Sonnet (`+0.0043` NDCG@10) may not be statistically meaningful.

### 10. Selected Qualitative Examples Are Not Representative Statistics

The group-meeting examples were deliberately selected successful cases. They demonstrate that the mechanism can
work but should not be used to estimate average query quality or hallucination rate.

## Questions for Fable

Please critique the problem formulation before proposing a more complex algorithm. Then rank the three most
promising next experiments by expected information gain, engineering cost, and risk of reward hacking.

1. Is hidden-candidate query generation identifiable under this input and target construction, especially for
   Personalized and Exploratory? What diagnostic would separate policy failure from irreducible target noise?
2. What reward provides useful within-group ordering below top 10 without primarily rewarding generic semantic
   similarity or meaningless movement from rank 80 to rank 70?
3. How should four intent losses be balanced in one shared policy when task difficulty and reward scale differ?
   Would per-intent advantage normalization, separate value baselines, gradient balancing, or adapters help?
4. Should the 100-250-token query become shorter, structured into weighted fields, or represented by multiple
   embeddings while still remaining an internal query rather than a visible-candidate reranker?
5. Is a frozen general embedding model the wrong bottleneck? If the retriever is adapted on MIND clicks and then
   frozen before GRPO, what controls are needed to avoid changing the task into ordinary recommendation?
6. Would pairwise preference learning over the four on-policy rollouts provide a better update than scalar GRPO
   when reward differences are small? If so, how should ties and noisy rank changes be handled?
7. What is the minimal clean ablation matrix needed to isolate prompt, causal context, intent balancing, rank
   percentile, and advantage normalization without rerunning every 400-step combination?
8. How should source collapse be measured and penalized without mixing credit across four separately sampled
   intent trajectories?

For each proposed experiment, please specify:

- the exact variable changed;
- the mechanism by which it should improve retrieval;
- the primary metric and fixed evaluation set;
- an early stopping or failure criterion;
- the result that would falsify the hypothesis.

## Reproducibility Artifacts

| Artifact | Path |
|---|---|
| Earlier post-6/30 attempts | `reports/updates_0710_en.md` |
| Dense retrieval design and V3 result | `reports/mind_multiintent_qwen_embedding_plan_0711.md` |
| Intent-causal protocol | `reports/mind_intent_retrieval_causal_0713.md` |
| Balanced reward V2 run | `reports/mind_intent_reward_v2_0714.md` |
| Unified three-version comparison | `reports/mind_three_version_test256/comparison.md` |
| Current presentation and examples | `reports/mind_grpo_group_meeting_0714.md` |
| Common test manifest | `data/processed/mind_semantic_common_test_256/manifest.csv` |
| V2 training manifest | `data/processed/mind_semantic_intent_causal_balanced_400/sample_manifest.csv` |
