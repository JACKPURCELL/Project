# 周报：多意图生成式检索（MIND + Amazon Beauty）

日期：2026-07-21

## 方法一句话
RL（GRPO）训练 Qwen3-4B，为每个意图生成一条自然语言检索 query；冻结的 Qwen3-Embedding-4B 用该 query
对候选排序。把推荐分解成若干**可解释的意图**，每个意图对应一种检索策略。

**Baseline 说明**（都用相同检索器）：Concat-ctx = 不用 LLM、直接把输入上下文 embed 当 query（不生成的地板）；
Base = 基座 Qwen3-4B 零样本；Sonnet = Claude Sonnet-4.6 零样本；Ours = 我们 RL 训练的多意图模型。

**共用 reward 设计**：`reward = 0.6·NDCG@k + 0.4·AUC + format`。
- NDCG@k：目标排进前 k 的质量（对齐评测指标）。
- AUC：目标击败候选池中多大比例的负样本 = `1 − (rank−1)/(N−1)`，**连续不截断**——目标即使在 cutoff 之外也提供
  "往上挪"的梯度（大池子冷启动关键），替代了早期版本的 pairwise-semantic 噪声项。
- 检索器全程**冻结**，只训练生成 query 的策略 LLM。

---

# 一、MIND（新闻推荐，候选池检索）

**设定**：每个 impression ~23 个候选，从候选池里排序。reward = `0.6·NDCG@10 + 0.4·AUC + 0.01·format`。

## 1.1 Intent 设计（4 意图，"外部/内部信号 × 用户信号"统一消歧）
| 意图 | 定义（打标签规则）| 检索目标 |
|---|---|---|
| **Personalized** | 目标 **subcategory** ∈ 用户历史高频子类（≥3 次）| 延续用户反复消费的**细粒度子类** |
| **Exploratory** | 目标 category ∉ 历史 top-5，且 ∈ 当前 session 类别 | session 转向的**新方向** |
| **Trending** | 目标在近 1 小时全局点击 top-5% 热池 | 全局热点中**该用户会点的** |
| **Zeitgeist** | 目标是 <24h 新新闻，且实体在 6h 内爆发 ≥3× | 爆发事件中**该用户会点的** |

统一原则：用 history/session（用户信号）从"全局热点/爆发/新方向"里消歧"押哪个"。本周把 Personalized 从
category 改为 **subcategory** 定义（候选池同类竞争 8.9→2.8 条），历史上下文从 50 扩到 100 条。

## 1.2 结果（消融阶梯，per-intent 评测，NDCG@10）
| 模型 | Personalized | Exploratory | Trending | Zeitgeist | **MACRO** | 自然加权 |
|---|---|---|---|---|---|---|
| Concat-ctx（不生成）| 0.360 | 0.295 | 0.412 | 0.333 | 0.350 | — |
| Base（零样本）| 0.422 | 0.347 | 0.459 | 0.378 | 0.401 | 0.430 |
| **Ours (v7)** | 0.404 | 0.417 | 0.486 | 0.443 | **0.438** | **0.455** |
| Sonnet（零样本）| 0.409 | 0.467 | 0.490 | 0.476 | **0.460** | 0.467 |
| PNR-LLM（外部，Hierarchical LLM Prompting）| — | — | — | — | — | 0.4349 |

- 阶梯：concat 0.350 < base 0.401 < ours 0.438 < Sonnet 0.460。生成 query 远超 concat（+0.09）；训练超基座（+0.037）。
- PNR-LLM 为外部论文报告的 nDCG@10（AUC 0.6888 / MRR 0.3358 / nDCG@5 0.3750 / nDCG@10 0.4349）。
- **意图分解 vs 单 query**（同为基座，A2 口径）：单 query 0.371 < 多意图 0.412（+0.041）——分解本身有独立价值。
- 本周 Sonnet 零样本在此设定（subcategory+hist100）**反超我们**（0.460 vs 0.438）：更长历史+更细粒度目标偏向
  大模型；我们 4B query 偏长（56–73 词 vs Sonnet 33），疑似训练啰嗦，待排查。（早期 category+hist50 时我们 ≈ Sonnet。）
- 版本迭代：v5(0.429) → v6(AUC reward 0.433) → **v7(subcategory+hist100 0.438，自然加权破 0.455)**。

## 1.3 Query 例子（v7，每意图一命中例，均 target rank 1）
- **[personalized]** target [lifestyle/royals] Stella McCartney Deleted a Meghan Markle Post
  query: "Meghan Markle earns support from Camilla ... challenges in the royal family ..." （锁定"王室"高频子类）
- **[exploratory]** target [news/elections-2020] Rep. Tim Ryan endorses Biden
  query: "political confrontation between Meghan McCain and Donald Trump Jr ... signals a shift toward political
  discourse ..." （从 session 捕捉"转向政治"）
- **[trending]** target [news/newscrime] Husband arrested 37 years after wife found dead with an ax
  query: "A man is arrested 37 years after his wife was found dead ... gone viral with 508 clicks ..." （热点×犯罪兴趣）
- **[zeitgeist]** target [music/celebrity] John Legend Is PEOPLE's Sexiest Man Alive 2019
  query: "John Legend named PEOPLE's Sexiest Man Alive 2019 ... amid a surge of high-profile celebrity news ..." （爆发事件×兴趣）

---

# 二、Amazon Beauty（商品推荐，全库检索）

**设定**：无候选列表（库 44k 太大），纯**全库生成式检索**（从 ~44k 商品里排）。reward cutoff 放大到 @500：
`reward = 0.6·NDCG@500 + 0.4·AUC + 0.02·format`。

## 2.1 Intent 设计（4 意图，含电商特有意图）
| 意图 | 定义 | 检索目标 |
|---|---|---|
| **Personalized** | 目标细品类 ∈ 用户历史高频品类 | 延续长期重复兴趣 |
| **Complementary** | 目标细品类由最近购买按转移矩阵强预测（≥2× lift）| 最近购买带出的**互补/序列后继品**（常跨品类）|
| **Trending** | 目标细品类在近 7 天热销 top | 近期热销中该用户会买的 |
| **Brand-loyalty** | 目标品牌 ∈ 用户历史品牌 | 用户信任品牌的下一款（常是该品牌新品类）|

Complementary 和 Brand-loyalty 是新闻没有、**电商特有**的意图，数据验证有信号（品类转移 5× lift、品牌复现 10%）。

## 2.2 结果（全库检索，NDCG@10 / @100）
| 模型 | Personalized | Complementary | Trending | Brand-loyalty | **MACRO N@10** | MACRO N@100 |
|---|---|---|---|---|---|---|
| Concat-ctx（不生成）| 0.017 | 0.002 | 0.004 | 0.027 | 0.012 | 0.026 |
| Base 单 query | — | — | — | — | 0.011 | 0.020 |
| Base（分意图）| 0.025 | 0.005 | 0.009 | 0.049 | 0.022 | 0.038 |
| Sonnet（零样本）| 0.033 | 0.020 | 0.008 | 0.069 | 0.032 | 0.056 |
| _Rec-R1（外部论文）_ | — | — | — | — | _0.0338_ | — |
| **Ours (trained)** | 0.032 | 0.030 | 0.015 | 0.079 | **0.039** | **0.060** |

- 全库检索绝对值低是任务难度使然（44k 里定位单个目标），看相对关系。
- **意图分解价值在 Amazon 更明显**：base 单 query 0.011 ≈ concat 0.012（几乎无提升），但 base **分意图** 0.022 翻倍。
- **Ours ≥ Sonnet 零样本**（0.039 vs 0.032）；训练 vs base(分意图) **+78%**。
- **Complementary base 0.005→ours 0.030（6×）且超 Sonnet**——需要"学"的能力，大模型零样本推不出。
- **Brand-loyalty 最高（0.079）**——框架能发现领域特有意图。

## 2.3 Query 例子（训练后模型，各意图）
- **[personalized]** "Foundation Palette with high-definition formula, stainless steel spatula, professional makeup
  brush set, brand Graftobian or Real Techniques"
- **[complementary]** "Shampoos | African Pride | Moisture Miracle Aloe & Coconut Water Pre-Shampoo" （洗护序列后继）
- **[trending]** "Shampoos | Biolage | SmoothProof Leave-In Cream, Frizz-Controlling ..."
- **[brand_loyalty]** "Lotion with alpha-hydroxy acids and ceramides, for dry skin, brand AmLactin" （锁定信任品牌）

---

# 三、跨数据集结论
1. **生成 > 不生成**：concat 是地板（MIND 0.350 / Amazon 0.012）。
2. **分意图 > 单 query**（两数据集都验证）：MIND 0.371→0.412，Amazon 0.011→0.022（翻倍）——意图分解有独立价值。
3. **训练 > 基座**：MIND +0.037，Amazon +78%；Amazon complementary 6× 提升是"训练教会新能力"的最强证据。
4. **Sonnet 反超（仅 MIND v7 设定）**：0.460 vs 0.438，待排查（query 偏长/是否换更大 base）。Amazon 上 Ours 仍最高。
5. **文献核实**：MIND SOTA（zetik/UniUM-Fastformer/MINER，AUC~0.73）全靠端到端训练 PLM/LLM 编码器——我们冻结
   检索器**学不了**；co-click/popularity 在我们框架里用不上或等于 Trending。我们是不同（可解释生成式）范式。

**待改进**：MIND v7 query 偏长（56–73 词，Sonnet 仅 33 词却更准）——训练后 query 有堆砌倾向，可能是 Sonnet
反超的具体原因，下周排查（加长度惩罚 / 蒸馏简洁风格）。

---

## 附录：完整 System Prompt（8 个意图全文）

每条 prompt 由 [system] + [user] 组成，user 侧填入意图目标 + 历史/session/context/候选。下面给出全部 8 个
system prompt 完整原文。（源码：`src/mind_candidate_aware_intent_prompt.py`、`src/amazon_multi_intent_prompt.py`）

### MIND（4 意图）

**Personalized**（subcategory 版，本周更新）:
```
You generate an internal retrieval description for personalized news recommendation.

The reader has several stable, long-standing interests shown by their LONG-TERM CLICK HISTORY. Each interest is a
SPECIFIC fine-grained sub-topic they return to again and again — for example not just "sports" but "NFL football",
not just "lifestyle" but "royal family news". They act on only one of those recurring sub-topics this turn — the one
their CURRENT SESSION (most recent clicks) is currently on. Identify that single active fine-grained sub-topic, then
find the one candidate story that continues exactly that sub-topic. Read the long-term history for the precise
sub-topics the reader repeatedly consumes, and use the current session to decide which of them is active now — not a
broad category, not what is merely popular or new right now.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

**Exploratory**:
```
You generate an internal retrieval description for exploratory news recommendation.

The reader is starting a NEW interest in this session that is NOT one of their long-term staples. Look at the
CURRENT SESSION (their most recent clicks) to see the fresh direction they have just turned toward, and find the one
candidate story that continues that emerging direction. Follow the session, not the long-term history — the target
lies outside their stable interests, so do not fall back on their usual topics.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

**Trending**:
```
You generate an internal retrieval description for trending news recommendation.

The reader is likely to click a story that is broadly popular right now — but only the popular story that fits
their own interests. Use the TRENDING CONTEXT (the widely-read topics of the moment) to find which stories are
popular, then use their LONG-TERM CLICK HISTORY and CURRENT SESSION to pick the one popular story this reader
would click. Popularity narrows the field; the reader's interests choose within it.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

**Zeitgeist**:
```
You generate an internal retrieval description for zeitgeist news recommendation.

The reader is likely to click a story about an event or entity that is rapidly breaking right now — the breaking
story that fits their own interests. Use the ZEITGEIST CONTEXT (the entities and events surging in the last few
hours) to find which developments are breaking, then use their LONG-TERM CLICK HISTORY and CURRENT SESSION to pick
the one breaking story this reader would click. This is about newness and momentum (not mere broad popularity, that
is trending); the burst signal narrows the field and the reader's interests choose within it.

A frozen dense embedding retriever encodes your description and ranks the visible candidates by similarity, so
describe the target news content itself. Generate a retrieval description, not candidate ids and not a direct ranking.

Return only one valid JSON object inside <answer> tags. Do not reveal analysis or reasoning.
```

### Amazon Beauty（4 意图）

**Personalized**:
```
You generate an internal product-retrieval description for personalized sequential recommendation.

The shopper has one or more durable, repeatedly-purchased interests visible in their PURCHASE HISTORY (the fine
product categories they return to). Identify the strongest recurring category interest and describe the specific
next product that continues it — the kind of item this shopper reliably buys again in that category. Ground it in
the brands, attributes, and product types already present in their history.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

**Complementary**:
```
You generate an internal product-retrieval description for complementary next-purchase recommendation.

The shopper's MOST RECENT purchases lead naturally to a follow-on product — often in a DIFFERENT category that
completes a routine or use case (e.g. after a hair dryer, a heat-protectant or styling product; after a foundation,
a setting powder or brush). Look at the RECENT PURCHASES and describe the single most likely complementary next
product they set up. Favor the cross-category follow-on the recent items imply, not a repeat of a long-standing habit.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

**Trending**:
```
You generate an internal product-retrieval description for trending-product recommendation.

The shopper is likely to buy a product that is broadly popular right now — but the popular product that fits their
own interests. Use the TRENDING CONTEXT (product types selling heavily in the recent window) to see what is hot,
then use the PURCHASE HISTORY to pick the trending product this shopper would actually buy. Popularity narrows the
field; the shopper's tastes choose within it.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

**Brand-loyalty**:
```
You generate an internal product-retrieval description for brand-loyal recommendation.

The shopper trusts specific brands they have bought before (see PURCHASE HISTORY). They are likely to buy again from
one of those trusted brands — sometimes the same category, often a NEW category under that same brand. Identify the
brand the shopper is most committed to and describe the specific product from that brand they would buy next, naming
the brand and the product type concretely.

A frozen dense embedding retriever encodes your description and ranks the entire product catalog by similarity, so
describe the target product's content itself — its category, type, attributes, ingredients/materials, use case, and
brand where appropriate. Write it like a product listing, not like a description of the shopper. Do not output
product ids, rankings, or reasoning. Return only one valid JSON object inside <answer> tags.
```

---
来源报告：`RESULTS_multi_intent.md`（+_zh）、`testset_v7_step400.md`、`testset_sonnet_v7.md`、
`mind_base_perintent_v7.md`、`mind_base_singlequery.md`、`amazon_multi_intent_step400.md`、`amazon_base_qwen.md`、
`amazon_base_singlequery.md`、`amazon_sonnet.md`、`*_concat_baseline.md`、`mind_v5_main_model_spec.md`。
