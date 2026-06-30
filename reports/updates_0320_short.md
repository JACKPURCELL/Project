## Short Report: Query-Generation Experiments

### Try 1: Target-click teacher queries

We first generated all teacher queries from the target clicks directly.

**Next-5 per-source Recall (@1 / @5)**

| Intent | Base 0-shot | SFT | Teacher ceiling |
|---|---:|---:|---:|
| Personalized | 0.168 / 0.448 | 0.184 / 0.474 | **0.512 / 0.675** |
| Exploratory | 0.090 / 0.329 | 0.092 / 0.369 | **0.767 / 0.819** |
| Trending | 0.133 / 0.443 | 0.154 / 0.438 | **0.600 / 0.752** |
| Zeitgeist | 0.259 / 0.510 | **0.259 / 0.510** | **0.834 / 0.919** |

SFT loss dropped from `9.1` to `1.28`, but recall barely improved over base 0-shot. The model mostly learned to imitate target-click teacher query style, instead of learning the connection from input profile/context to future clicked items.

### Try 2: Internal entity-level retrieval queries

We changed the query type from user-facing search text to internal retrieval queries. These queries are not shown to users. They can contain entities, categories, subcategories, aliases, event names, and Boolean-style keyword groups.

Good query:

```text
("NBA" OR "Lakers" OR "LeBron James" OR "Anthony Davis")
AND ("playoffs" OR "trade rumors" OR "injury update" OR "season preview")
```

Bad query:

```text
The user is interested in basketball news.
```

Output example:

```json
{
  "Personalized": "(\"NBA\" OR \"Lakers\" OR \"LeBron James\") AND (\"playoffs\" OR \"trade rumors\" OR \"injury update\")",
  "Exploratory": "(\"streaming series\" OR \"new movie release\" OR \"celebrity interview\") AND (\"review\" OR \"trailer\" OR \"behind the scenes\")",
  "Trending": "(\"impeachment hearing\" OR \"White House\" OR \"Congress\") AND (\"latest\" OR \"breaking\" OR \"live updates\")",
  "Zeitgeist": "(\"California wildfire\" OR \"power outage\" OR \"evacuation order\") AND (\"damage\" OR \"rescue\" OR \"emergency response\")"
}
```

Changes:

- Use BM25 as the main frozen retriever, because entity-level queries are lexical rather than natural-language questions.
- Keep BGE/hybrid as comparison backends.
- Use multi-query union recall: a clicked item is counted as hit if any query retrieves it into top-K. The denominator is the number of ground-truth clicked items.
- Replace teacher imitation with direct RL: optimize the query generator using frozen retriever Recall/NDCG reward.

### Reward

Version 1: Recall@5 reward

```text
R_total = R_recall@5 + 0.1 * R_format + 0.1 * R_cross
```

Version 2: NDCG@5 reward

```text
R_total = R_ndcg@5 + 0.1 * R_format + 0.1 * R_cross
```

- `retrieval_reward`: Recall@5 or NDCG@5 from the frozen retriever.
- `format_reward`: valid flat JSON, exactly four keys, string values, non-empty queries, length within cap.
- `cross_reward`: penalizes source collapse when the four source queries are identical or near-duplicate.

### Current GRPO result

No-think BM25 direct-GRPO ran to `global_step_400`. Format was stable, but reward/recall did not show a clear upward trend.

```text
val_score      0.6259
val_retrieval  0.4259
union_recall   0.4624
parse_success  1.0
avg_q_len      18.22
```

![No-think BM25 GRPO 400-step reward/loss curves](figures/grpo_no_think_400step_loss_reward.png)

![No-think BM25 GRPO 400-step per-intent Recall@5](figures/grpo_no_think_400step_per_intent_recall.png)

### Dataset issue

MIND is originally a reranking dataset: the model should see the candidate news list and output a ranking. Rec-R1 follows this setup by giving candidate items to the LLM and asking it to rank them.

Our current branch treats MIND as retrieval-query generation:

```text
profile/context -> generated query -> frozen retriever -> retrieved news
```

This is closer to first-stage retrieval than MIND reranking. The reward can be weak because the policy does not see the candidate list, while the reward is still computed inside candidate pools.

Amazon Beauty may be a cleaner fit for this setup because it is closer to recommendation/retrieval:

```text
user history -> generated query -> retriever -> retrieved items
```

Next check: keep the MIND rerank setting separate from the internal-query retrieval setting, and try Amazon Beauty as the cleaner retrieval-style dataset.
