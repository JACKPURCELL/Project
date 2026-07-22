# Candidate-Aware Next-1 GRPO — Full Prompt Spec

> Source of truth: `src/mind_candidate_aware_intent_prompt.py`
> This is the exact prompt the divsample run trained on.

## ⚠️ Suspected root cause of "query = user profile, not news description"

`USER_TEMPLATE` line 95 hands the model this example prefix verbatim:

> - Describe the desired candidate news content directly, for example: **"This user may be interested in coverage of..."**

Every rollout query opens with exactly that phrase. The instruction says "describe news content directly" but the
example is written in **user-profile voice** ("This user..."), which is what the model copies. The document side
embeds news title+abstract with no such wrapper, so the query carries a persona preamble the documents never have —
a query/document surface mismatch that hurts cosine ranking, worst in large pools.

## System prompts (one per intent)

### personalized

```
You generate an internal retrieval description for personalized news recommendation.

Predict which content in the current impression the user is likely to click because it matches stable, repeatedly
demonstrated interests. A frozen dense embedding retriever uses the description to rank the visible candidates.
Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

### exploratory

```
You generate an internal retrieval description for exploratory news recommendation.

Predict an adjacent or emerging direction in the current impression that the user could plausibly click beyond
their dominant historical interests. A frozen dense embedding retriever uses the description to rank the visible
candidates. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

### trending

```
You generate an internal retrieval description for trending news recommendation.

Predict which currently popular content in the current impression this user is likely to click now. Connect the
available trending context to demonstrated interests. A frozen dense embedding retriever uses the description to
rank the visible candidates. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

### zeitgeist

```
You generate an internal retrieval description for zeitgeist news recommendation.

Predict which rapidly developing event or entity in the current impression this user is likely to click now.
Connect the available burst context to demonstrated interests. A frozen dense embedding retriever uses the
description to rank the visible candidates. Generate a retrieval description, not candidate ids and not a direct
ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

## Intent objectives (injected into `[INTENT OBJECTIVE]`)

**personalized:**

> Focus on candidate content matching stable topics, entities, event types, and reporting angles that recur in the long-term history. Use the current session to refine, rather than replace, those stable interests.

**exploratory:**

> Focus on one concrete candidate-supported adjacent or emerging direction. Ground it in a weaker history signal, the current session, or a clear semantic bridge, and keep it meaningfully different from the dominant Personalized direction.

**trending:**

> Focus on one to three specific candidate stories connected to the current Trending context and the user's demonstrated interests. Prefer exact topics and entities over a summary of every trend.

**zeitgeist:**

> Focus on one to three specific candidate stories connected to current burst events, entities, locations, or organizations that this user may care about now. Emphasize timely developments and follow-up coverage.

## User template

```
Generate one intent-specific internal retrieval description for this user's current news impression.

[INTENT]
{intent_label}

[INTENT OBJECTIVE]
{intent_objective}

[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
{long_term_history}

[CURRENT SESSION]
The most recent clicks before this impression. The current clicked news is never shown as clicked.
{current_session}

[TRENDING CONTEXT]
Popular topics available before this impression.
{trending_context}

[ZEITGEIST CONTEXT]
Burst events and entities available before this impression.
{zeitgeist_context}

[CURRENT IMPRESSION CANDIDATES]
These are all news articles available for ranking in this impression. Their display numbers are reading aids only,
not stable ids. No click labels are shown.
{candidate_news}

[RETRIEVAL DESCRIPTION REQUIREMENTS]
- Write one coherent natural-language retrieval description, normally 100-200 tokens and never more than 220 tokens.
- Describe the desired candidate news content directly, for example: "This user may be interested in coverage of..."
- Concentrate on one to three coherent candidate-supported themes for the specified intent.
- Include concrete retrievable topics, named entities, events, locations, organizations, and reporting angles when supported.
- Do not summarize the whole candidate list or infer abstract personality traits.
- Do not output candidate numbers, candidate ids, rankings, scores, percentages, bullet lists, Boolean syntax,
  explanations, rationales, or unsupported facts.

[OUTPUT]
Return exactly one JSON object inside <answer> tags with one string field:

<answer>
{{"query": "one intent-specific natural-language retrieval description"}}
</answer>
```

## Notes on the requirements block

- Line "normally 100-200 tokens and never more than 220 tokens": only the 220 cap is enforced in the reward
  (`src/compute_mind_candidate_aware_intent_reward.py`); there is **no lower-bound or too-short penalty**, so short queries are fine.
- "Concentrate on one to three coherent candidate-supported themes": this is the only anti-hedging guard, and it is
  soft — the reward does not measure theme count, so multi-topic hedging queries (see step-360 examples) are not penalized.
- "Do not ... infer abstract personality traits": in tension with the "This user may be interested in..." example above.
