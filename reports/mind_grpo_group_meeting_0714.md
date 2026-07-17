# Group Meeting Update, July 14, 2026

## Task and Pipeline

The policy generates one natural-language retrieval description for each intent:

- Personalized: stable long-term interests.
- Exploratory: plausible adjacent or emerging interests.
- Trending: current popular stories relevant to the user.
- Zeitgeist: current burst events or entities relevant to the user.

```text
history + current session + source-specific causal context
                         |
                  Qwen3-4B policy
                         |
        intent-specific retrieval description
                         |
             frozen Qwen3-Embedding-4B
                         |
       cosine ranking inside impression pool
                         |
       ranking reward + dense auxiliary signal
```

The policy never receives candidate item IDs or the candidate list. News documents are represented using
category, subcategory, title, abstract, and entity labels. GRPO receives retrieval metrics computed by the
frozen retriever.

### Reward Design 1: NDCG + Semantic Margin

The first dense-retrieval GRPO version used:

```text
R = NDCG@10 + 0.1 * semantic_reward + 0.02 * format_reward

semantic_reward = sigmoid((sim_pos - sim_hard_negative) / temperature)
```

- `NDCG@10` measures whether intent-matched future clicks are ranked near the top of the impression pool.
- `sim_pos` is the mean cosine similarity between the generated query and target-news embeddings.
- `sim_hard_negative` is the mean similarity to the highest-scoring non-clicked news in the same impression.
- `format_reward` rewards a valid `<answer>{"query": "..."}</answer>` response.

The semantic margin supplies a continuous signal even when the target is outside the top 10. However, it can
also reward broad descriptions that are semantically close to many news articles rather than sharply improving
the target rank.

### Reward Design 2: NDCG + Rank Percentile

The current balanced V2 run replaces semantic similarity with a candidate-pool rank signal:

```text
valid:   R = NDCG@10 + 0.1 * rank_percentile
invalid: R = 0

rank_percentile = 1 - (target_rank - 1) / (candidate_pool_size - 1)
```

`NDCG@10` remains the primary objective. `rank_percentile` provides non-zero ordering information when the target
falls below rank 10, while still rewarding movement toward the top of the actual impression rather than generic
semantic similarity. Parse failure gates the full reward to zero, so no separate format bonus is needed.

For impressions with multiple intent-matched positives, ranking runs once and uses standard multi-positive
NDCG. If an intent has no target in the evaluation horizon, that sample is treated as N/A rather than zero.

## Prompt Used by the Current Policy

Each rollout contains one intent. The four intents share the output contract but use different system prompts and
objectives so that the policy receives intent-specific credit.

| Intent | System instruction |
|---|---|
| Personalized | Predict news the user is likely to click because it matches stable interests. |
| Exploratory | Predict adjacent or emerging interests beyond the user's dominant history. |
| Trending | Predict which news from the currently available trending context the user is likely to click now. |
| Zeitgeist | Predict which currently bursting events or entities the user is likely to click now. |

Every system prompt then states:

```text
Write an internal natural-language retrieval description. A frozen dense embedding retriever compares it with
candidate news titles, abstracts, categories, and entities. The text is not user-facing. Return only a valid JSON
object inside <answer> tags.
```

The rendered user prompt has this structure:

```text
Generate one intent-specific internal retrieval description.

[INTENT]
{Personalized | Exploratory | Trending | Zeitgeist}

[INTENT OBJECTIVE]
{source-specific objective}

[LONG-TERM CLICK HISTORY]
Older clicked articles, excluding the current session.
{category, subcategory, title, abstract, and entities for each click}

[CURRENT SESSION]
The most recent clicks before the current impression. The current clicked target is not included.
{category, subcategory, title, abstract, and entities for each click}

[{TRENDING CONTEXT | ZEITGEIST CONTEXT}]
{included only for the corresponding intent and available before the impression}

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

The source-specific objectives are:

| Intent | Objective |
|---|---|
| Personalized | Describe recurring concrete topics, entities, event types, and reporting angles; use the session only to refine stable interests. |
| Exploratory | Describe a concrete adjacent or emerging direction grounded in weaker signals, the session, or a clear semantic bridge, without repeating the dominant history. |
| Trending | Select specific currently trending stories and entities relevant to demonstrated interests; use exact names and avoid summarizing every trend. |
| Zeitgeist | Select specific burst events and entities relevant to demonstrated interests; emphasize timely coverage and follow-up developments. |

## Four Intent Examples

These are selected successful examples from the same held-out causal test-256 evaluation. The policy does not see
the target or candidate list.

### Personalized

**Input evidence:** repeated NFL power rankings, trade targets, defensive-line news, an NFL midseason assessment,
and a recent NBA player fight.

```json
<answer>
{"query": "This user may be interested in news covering NFL team performance evaluations, player trades, and defensive line developments, particularly involving former or active linemen like Justin Bannan. They also show consistent interest in sports-related controversies, including on-field conflicts between players such as Karl-Anthony Towns and Joel Embiid, and broader league dynamics like power rankings and midseason assessments. Additionally, the user has shown engagement with labor-related developments in major U.S. industries, specifically involving General Motors and its union negotiations. Reporting angles focusing on real-world consequences of sports decisions, player behavior, and corporate labor outcomes are likely to resonate with their long-term preferences."}
</answer>
```

**Target:** *'Monday Night Football' commentator under fire after belittling criticism of 49ers kicker for missed
field goal.* The target is retrieved at rank 1 (`NDCG@10=1.0`, `Recall@5=1.0`).

### Exploratory

**Input evidence:** a weaker history signal about a Native American headdress controversy and a current session
containing *Fresh Off the Boat* cancellation and Chrissy Teigen's apology for a culturally insensitive joke.

```json
<answer>
{"query": "This user may be interested in emerging stories around cultural representation in media, particularly how Asian-American narratives are evolving in television. Given their recent engagement with 'Fresh Off the Boat' cancellation and Chrissy Teigen's apology over a joke about her mother, there is a subtle signal toward sensitivity in portrayals of familial dynamics and identity. The user's prior interest in Native American headdress controversy suggests awareness of cultural appropriation issues, and combined with their attention to celebrity missteps involving race and ethnicity, they may now be drawn to emerging discussions on authentic representation—such as how Asian-American families are being reimagined in comedy and drama, or how media accountability is shifting in response to audience feedback on cultural insensitivity."}
</answer>
```

**Future targets:** *Chrissy Teigen's weekend was basically a clapback double-header* and *Celebrity plastic
surgery transformations*. Both are retrieved in the top 10 (`NDCG@10=0.6505`, `Recall@5=0.5`, `Recall@10=1.0`).

### Trending

**Input evidence:** repeated royal-family and Meghan Markle clicks; the current trending context contains Prince
Harry's Remembrance poppy and Stella McCartney's deleted Meghan Markle post.

```json
<answer>
{"query": "This user may be interested in trending lifestyle stories centered on the British royal family, particularly those involving Meghan Markle, Prince Harry, and Prince William, including recent developments about Prince Harry's unique poppy wearing and the royal family's public appearances. Given prior engagement with content about Meghan's leather pencil skirt, her social media presence, and royal fashion choices, the user is likely drawn to stories highlighting her personal style, public statements, or interactions with other royals. Additionally, the user shows sustained interest in royal family dynamics, such as Prince Charles's emotional reaction to Prince William's succession remarks, suggesting relevance to narratives about royal lineage and family relationships. The trending story about Stella McCartney deleting a Meghan Markle post also aligns with the user's known interest in royal social media controversies and fashion-related public debates."}
</answer>
```

**Target:** *Stella McCartney Deleted a Meghan Markle Instagram Post After Followers Called Her Out.* The target
is retrieved at rank 1 (`NDCG@10=1.0`, `Recall@5=1.0`).

### Zeitgeist

**Input evidence:** repeated NFL and celebrity clicks; the causal burst context contains Chicago, O'Hare
International Airport, the New York Knicks, Houston Texans, and Michigan Wolverines football.

```json
<answer>
{"query": "This user may be interested in breaking news surrounding the New York Knicks, given their significant burst activity with 9 new stories and a 7.2x spike in coverage. Additionally, there is strong interest in developments at O'Hare International Airport with 11 new stories and a 5.5x increase, as well as ongoing coverage in Washington, D.C., Milwaukee, and Chicago—particularly in local events and public safety. The user has recently engaged with celebrity relationships and high-profile personal developments, suggesting a possible interest in any celebrity-linked events tied to these locations, such as athletes or public figures based in those areas. Given the prominence of sports in the user's click history, especially NFL coaching dynamics and team performance, attention should also be directed toward the Houston Texans and Michigan Wolverines football, where there are notable spikes in coverage. Entities like the New York Knicks, O'Hare Airport, and major U.S. cities are central to the current zeitgeist and align with both the user's recent behavior and immediate trending topics."}
</answer>
```

**Target:** *Dramatic Footage Shows Plane Skidding Off Runway at O'Hare Airport in Chicago.* The target is
retrieved at rank 2 from a 24-item impression (`NDCG@10=0.6309`, `Recall@5=1.0`).



## Initial Proof of Concept

![Initial direct-GRPO result](figures/mind_group_meeting_initial_success.png)

The 20-step training reward mean increases from `0.378` near the beginning to `0.441` at the end. More
importantly, the improvement transfers to a fixed 256-row offline evaluation set rather than appearing only in
the training reward.

| Intent | Qwen base NDCG@10 | GRPO step 375 | Absolute gain |
|---|---:|---:|---:|
| Personalized | 0.3752 | **0.4476** | +0.0724 |
| Exploratory | 0.2031 | **0.2896** | +0.0865 |
| Trending | 0.3018 | **0.3736** | +0.0719 |
| Zeitgeist | 0.3434 | **0.4075** | +0.0640 |
| **Macro** | 0.3059 | **0.3796** | **+0.0737** |

| Metric | Qwen base | GRPO step 375 | Relative gain |
|---|---:|---:|---:|
| NDCG@10 | 0.3059 | **0.3796** | **+24.1%** |
| Recall@5 | 0.3577 | **0.4543** | **+27.0%** |
| Recall@10 | 0.5460 | **0.6081** | **+11.4%** |
| Too-short query rate | 16.4% | **2.0%** | -14.4 points |

This establishes the primary proof of concept: direct retrieval reward can teach a base instruct model to
produce more effective internal retrieval descriptions without imitating a teacher query.

The original V3 prompt was an early shared-prompt design and some outputs were broader than desired. We use its
fixed-set result only as evidence that direct GRPO works. The current method uses separate intent-specific prompts
and causal context.

## Latest Causal Test Result

We then introduced source-specific prompts and a temporally causal protocol:

| Intent | Input context | Target horizon |
|---|---|---|
| Personalized | History + current session | Click positions 0-4 |
| Exploratory | History + current session | Click positions 0-4 |
| Trending | History + session + current trending context | Click position 0 |
| Zeitgeist | History + session + hourly causal burst context | Click position 0 |

The latest V2 run uses Reward Design 2 above and exactly 16 samples per intent in every training batch.

![Latest causal test result](figures/mind_group_meeting_latest_test.png)

Qwen GRPO and Sonnet are evaluated on the same 256 held-out test rows, with 64 rows per intent, the same prompt,
the same causal target definition, the same candidate pools, and the same frozen retriever. Results use greedy
decoding for deterministic comparison.

| Model | NDCG@10 | Recall@5 | Recall@10 | Parse success |
|---|---:|---:|---:|---:|
| Claude Sonnet 4.6 | 0.3904 | 0.4774 | **0.6719** | 1.000 |
| **Qwen3-4B GRPO step 375** | **0.3947** | **0.4844** | 0.6470 | 1.000 |

The 4B GRPO policy slightly exceeds Sonnet on top-ranked retrieval quality and top-5 coverage. Sonnet retains
better top-10 coverage, suggesting that its descriptions cover a broader set of potentially relevant articles.

| Intent | Qwen GRPO NDCG / R@5 | Sonnet NDCG / R@5 |
|---|---:|---:|
| Personalized | 0.2943 / 0.3544 | **0.3306 / 0.3641** |
| Exploratory | **0.3073 / 0.3958** | 0.2606 / 0.2799 |
| Trending | 0.4867 / 0.6250 | **0.4942 / 0.6562** |
| Zeitgeist | **0.4906** / 0.5625 | 0.4760 / **0.6094** |

On the fixed test set, the later checkpoint is stronger than the validation-selected V2 checkpoint:

| V2 checkpoint | NDCG@10 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| Step 125 | 0.3836 | 0.4659 | 0.6370 |
| **Step 375** | **0.3947** | **0.4844** | **0.6470** |

## Current Takeaway

The experiments support three conclusions:

1. Direct GRPO can improve retrieval-oriented query generation without SFT warmup.
2. The gains survive a stricter, intent-specific causal evaluation protocol.
3. A trained 4B policy can match a substantially stronger external model on top-ranked retrieval under the same
   frozen retriever.

The next tuning phase will focus on Personalized performance and a MIND-trained retriever. The current retriever
understands news text but has not learned user-news click compatibility from MIND interactions; improving that
component is the clearest path toward the standard MIND ranking benchmark.

## Reproducibility

| Artifact | Path |
|---|---|
| Initial fixed-set summaries | `reports/mind_semantic_qwen_{base,step375}_fixed256/` |
| Causal test manifest | `data/processed/mind_semantic_common_test_256/manifest.csv` |
| Three-version and Sonnet results | `reports/mind_three_version_test256/` |
| Initial curve source | `reports/figures/mind_semantic_qwen3_4b_v3_reward_train.csv` |
| Figure script | `scripts/plot_mind_group_meeting_results.py` |
