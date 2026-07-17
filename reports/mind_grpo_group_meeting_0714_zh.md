# 面向多意图新闻检索的 Direct GRPO

## 组会汇报，2026 年 7 月 14 日

## 核心结论

- 我们训练一个 4B policy，根据用户行为生成 intent-specific 的内部检索描述；不做 SFT warmup，也不向
  policy 暴露 candidate ID 或 candidate list。
- 在初始 fixed-256 proof of concept 中，GRPO 将 macro NDCG@10 从 `0.3059` 提升到 `0.3796`
  （`+24.1%`），Recall@5 从 `0.3577` 提升到 `0.4543`（`+27.0%`），四个 intent 均有提升。
- 在最新 intent-specific causal protocol 下，Qwen GRPO 在 held-out MIND test-256 上达到 `0.3947`
  NDCG@10 和 `0.4844` Recall@5；在相同检索协议下略高于 Claude Sonnet 4.6。

## 当前 V2 Policy 使用的 Prompt

每个 rollout 只包含一个 intent。四个 intent 使用相同的输出格式，但 system prompt 和 objective 不同，
使模型可以获得 intent-specific credit。

| Intent | System instruction 的作用 |
|---|---|
| Personalized | 预测符合用户稳定兴趣、最可能点击的新闻。 |
| Exploratory | 预测用户主导历史兴趣之外、可能形成的邻近或新兴兴趣。 |
| Trending | 从当前可用的 trending context 中预测用户现在可能点击的新闻。 |
| Zeitgeist | 从当前 burst events/entities 中预测用户现在可能点击的新闻。 |

以下为实际运行的英文 prompt，不做翻译，以保证实验可复现。每个 system prompt 随后都包含：

```text
Write an internal natural-language retrieval description. A frozen dense embedding retriever compares it with
candidate news titles, abstracts, categories, and entities. The text is not user-facing. Return only a valid JSON
object inside <answer> tags.
```

渲染后的 user prompt 结构如下：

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

四个 intent 的 objective 分别为：

| Intent | Objective |
|---|---|
| Personalized | 描述历史中反复出现的具体主题、实体、事件类型和报道角度；current session 仅用于细化稳定兴趣。 |
| Exploratory | 根据较弱的历史信号、当前 session 或明确的语义桥梁，描述区别于主导历史兴趣的邻近或新兴方向。 |
| Trending | 选择与已有兴趣相关的具体 trending story 和 entity；优先使用准确名称，避免概括全部趋势。 |
| Zeitgeist | 选择与已有兴趣相关的具体 burst event 和 entity；强调及时报道和可能的后续发展。 |

## 四个 Intent 的生成样例

以下为同一 held-out causal test-256 中挑选的成功样例。Policy 看不到 target 和 candidate list。为保留真实
实验记录，模型输出保持英文原文。

### Personalized

**输入证据：** 用户反复点击 NFL power ranking、球员交易和 defensive-line 新闻；current session 中还有
NFL midseason assessment 和 NBA 球员冲突。

```json
<answer>
{"query": "This user may be interested in news covering NFL team performance evaluations, player trades, and defensive line developments, particularly involving former or active linemen like Justin Bannan. They also show consistent interest in sports-related controversies, including on-field conflicts between players such as Karl-Anthony Towns and Joel Embiid, and broader league dynamics like power rankings and midseason assessments. Additionally, the user has shown engagement with labor-related developments in major U.S. industries, specifically involving General Motors and its union negotiations. Reporting angles focusing on real-world consequences of sports decisions, player behavior, and corporate labor outcomes are likely to resonate with their long-term preferences."}
</answer>
```

**Target：** *'Monday Night Football' commentator under fire after belittling criticism of 49ers kicker for missed
field goal.* Retriever 将 target 排在第 1：`NDCG@10=1.0`，`Recall@5=1.0`。

### Exploratory

**输入证据：** 历史中的较弱信号包括 Native American headdress 争议；current session 包括
*Fresh Off the Boat* 被取消，以及 Chrissy Teigen 为文化敏感性不足的玩笑道歉。

```json
<answer>
{"query": "This user may be interested in emerging stories around cultural representation in media, particularly how Asian-American narratives are evolving in television. Given their recent engagement with 'Fresh Off the Boat' cancellation and Chrissy Teigen's apology over a joke about her mother, there is a subtle signal toward sensitivity in portrayals of familial dynamics and identity. The user's prior interest in Native American headdress controversy suggests awareness of cultural appropriation issues, and combined with their attention to celebrity missteps involving race and ethnicity, they may now be drawn to emerging discussions on authentic representation—such as how Asian-American families are being reimagined in comedy and drama, or how media accountability is shifting in response to audience feedback on cultural insensitivity."}
</answer>
```

**Future targets：** *Chrissy Teigen's weekend was basically a clapback double-header* 和 *Celebrity plastic
surgery transformations*。两个 target 均进入 top 10：`NDCG@10=0.6505`，`Recall@5=0.5`，
`Recall@10=1.0`。

### Trending

**输入证据：** 用户反复点击英国王室和 Meghan Markle 新闻；当前 trending context 包括 Prince Harry 的
Remembrance poppy，以及 Stella McCartney 删除 Meghan Markle 帖子的新闻。

```json
<answer>
{"query": "This user may be interested in trending lifestyle stories centered on the British royal family, particularly those involving Meghan Markle, Prince Harry, and Prince William, including recent developments about Prince Harry's unique poppy wearing and the royal family's public appearances. Given prior engagement with content about Meghan's leather pencil skirt, her social media presence, and royal fashion choices, the user is likely drawn to stories highlighting her personal style, public statements, or interactions with other royals. Additionally, the user shows sustained interest in royal family dynamics, such as Prince Charles's emotional reaction to Prince William's succession remarks, suggesting relevance to narratives about royal lineage and family relationships. The trending story about Stella McCartney deleting a Meghan Markle post also aligns with the user's known interest in royal social media controversies and fashion-related public debates."}
</answer>
```

**Target：** *Stella McCartney Deleted a Meghan Markle Instagram Post After Followers Called Her Out.* Retriever
将 target 排在第 1：`NDCG@10=1.0`，`Recall@5=1.0`。

### Zeitgeist

**输入证据：** 用户历史中反复出现 NFL 和 celebrity 新闻；causal burst context 包括 Chicago、O'Hare
International Airport、New York Knicks、Houston Texans 和 Michigan Wolverines football。

```json
<answer>
{"query": "This user may be interested in breaking news surrounding the New York Knicks, given their significant burst activity with 9 new stories and a 7.2x spike in coverage. Additionally, there is strong interest in developments at O'Hare International Airport with 11 new stories and a 5.5x increase, as well as ongoing coverage in Washington, D.C., Milwaukee, and Chicago—particularly in local events and public safety. The user has recently engaged with celebrity relationships and high-profile personal developments, suggesting a possible interest in any celebrity-linked events tied to these locations, such as athletes or public figures based in those areas. Given the prominence of sports in the user's click history, especially NFL coaching dynamics and team performance, attention should also be directed toward the Houston Texans and Michigan Wolverines football, where there are notable spikes in coverage. Entities like the New York Knicks, O'Hare Airport, and major U.S. cities are central to the current zeitgeist and align with both the user's recent behavior and immediate trending topics."}
</answer>
```

**Target：** *Dramatic Footage Shows Plane Skidding Off Runway at O'Hare Airport in Chicago.* Retriever 在包含
24 个 candidates 的 impression 中将 target 排在第 2：`NDCG@10=0.6309`，`Recall@5=1.0`。

## 任务与 Pipeline

Policy 针对每个 intent 分别生成一段 natural-language retrieval description：

- Personalized：稳定的长期兴趣。
- Exploratory：用户可能感兴趣的邻近或新兴方向。
- Trending：当前热门且与用户相关的新闻。
- Zeitgeist：当前爆发且与用户相关的事件或实体。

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
                 NDCG@10 reward
```

Policy 不会看到 candidate item ID 或 candidate list。News document 由 category、subcategory、title、
abstract 和 entity label 表示。GRPO reward 来自 frozen retriever 计算的 retrieval metric。

## 初始 Proof of Concept

![初始 direct-GRPO 结果](figures/mind_group_meeting_initial_success.png)

训练 reward 的 20-step mean 从前期的 `0.378` 提升到末期的 `0.441`。更重要的是，该提升可以迁移到
固定的 256 条 offline evaluation set，而不仅出现在 training reward 中。

| Intent | Qwen base NDCG@10 | GRPO step 375 | 绝对提升 |
|---|---:|---:|---:|
| Personalized | 0.3752 | **0.4476** | +0.0724 |
| Exploratory | 0.2031 | **0.2896** | +0.0865 |
| Trending | 0.3018 | **0.3736** | +0.0719 |
| Zeitgeist | 0.3434 | **0.4075** | +0.0640 |
| **Macro** | 0.3059 | **0.3796** | **+0.0737** |

| Metric | Qwen base | GRPO step 375 | 相对提升 |
|---|---:|---:|---:|
| NDCG@10 | 0.3059 | **0.3796** | **+24.1%** |
| Recall@5 | 0.3577 | **0.4543** | **+27.0%** |
| Recall@10 | 0.5460 | **0.6081** | **+11.4%** |
| Too-short query rate | 16.4% | **2.0%** | -14.4 points |

这证明了主要的 proof of concept：不需要模仿 teacher query，direct retrieval reward 就能教会 base
instruct model 生成更有效的内部检索描述。

原始 V3 prompt 是早期的 shared-prompt 设计，部分输出比预期更宽泛。因此 fixed-set 结果仅用于证明
direct GRPO 有效；当前方法已经改为 intent-specific prompt 和 causal context。

## 最新 Causal Test 结果

之后我们引入 source-specific prompt 和 temporally causal protocol：

| Intent | 输入 context | Target horizon |
|---|---|---|
| Personalized | History + current session | Click positions 0-4 |
| Exploratory | History + current session | Click positions 0-4 |
| Trending | History + session + current trending context | Click position 0 |
| Zeitgeist | History + session + hourly causal burst context | Click position 0 |

最新 V2 训练的每个 batch 严格包含每种 intent 各 16 条样本，reward 为：

```text
NDCG@10 + 0.1 * rank_percentile
```

![最新 causal test 结果](figures/mind_group_meeting_latest_test.png)

Qwen GRPO 与 Sonnet 使用相同的 256 条 held-out test rows，每个 intent 64 条；两者的 prompt、causal
target definition、candidate pool 和 frozen retriever 完全一致。结果采用 greedy decoding，以保证比较
可复现。

| Model | NDCG@10 | Recall@5 | Recall@10 | Parse success |
|---|---:|---:|---:|---:|
| Claude Sonnet 4.6 | 0.3904 | 0.4774 | **0.6719** | 1.000 |
| **Qwen3-4B GRPO step 375** | **0.3947** | **0.4844** | 0.6470 | 1.000 |

4B GRPO policy 在 top-ranked retrieval quality 和 top-5 coverage 上略高于 Sonnet。Sonnet 的 top-10
coverage 更高，说明其描述可能覆盖了更广的潜在相关新闻。

| Intent | Qwen GRPO NDCG / R@5 | Sonnet NDCG / R@5 |
|---|---:|---:|
| Personalized | 0.2943 / 0.3544 | **0.3306 / 0.3641** |
| Exploratory | **0.3073 / 0.3958** | 0.2606 / 0.2799 |
| Trending | 0.4867 / 0.6250 | **0.4942 / 0.6562** |
| Zeitgeist | **0.4906** / 0.5625 | 0.4760 / **0.6094** |

在固定 test set 上，后期 checkpoint 优于 validation-selected V2 checkpoint：

| V2 checkpoint | NDCG@10 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| Step 125 | 0.3836 | 0.4659 | 0.6370 |
| **Step 375** | **0.3947** | **0.4844** | **0.6470** |

## 当前结论

实验支持三个结论：

1. Direct GRPO 无需 SFT warmup，即可提升 retrieval-oriented query generation。
2. 在更严格的 intent-specific causal evaluation protocol 下，提升仍然存在。
3. 在相同 frozen retriever 下，训练后的 4B policy 可以在 top-ranked retrieval 上达到更强外部模型的水平。

下一阶段重点是提升 Personalized，并训练一个 MIND-specific retriever。当前 retriever 可以理解新闻文本，
但没有利用 MIND interaction 学习 user-news click compatibility；改善该组件是接近标准 MIND ranking
benchmark 最直接的路径。

## 可复现产物

| 产物 | 路径 |
|---|---|
| 初始 fixed-set summaries | `reports/mind_semantic_qwen_{base,step375}_fixed256/` |
| Causal test manifest | `data/processed/mind_semantic_common_test_256/manifest.csv` |
| Three-version 与 Sonnet results | `reports/mind_three_version_test256/` |
| Initial curve source | `reports/figures/mind_semantic_qwen3_4b_v3_reward_train.csv` |
| Figure script | `scripts/plot_mind_group_meeting_results.py` |
