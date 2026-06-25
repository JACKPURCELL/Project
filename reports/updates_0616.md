# 组会讨论 — SFT 数据构造（多意图 Query 生成）

> 本文是 `sft_examples.md` 的中文版，内容一致。Query 字符串保留英文（它们是在英文新闻数据
> MIND 上真实生成的输出），prompt 字段名（PROFILE/SESSION/CONTEXT/INTENT）也保留原样。

## 讨论点（请大家过一遍）

**1. 检查下面这个 worked example 是否符合预期。** 输入 → 四条 query 的对应关系对不对？四个意图
是否明显不同？每条 query 是否真能召回它对应的 ground-truth 点击？有没有哪条看着不对 / 太泛 /
粒度不合适？

**2. 我们刻意构造的几类特殊样本。** 自然日志里绝大多数是「延续型」（profile 和 session 一致）。
为了教 H2，我们**主动注入**冲突 / 画像缺失的情形。三个桶（括号内是当前 pipeline 在
MIND-small 上的真实占比）：

| 类型 | 是什么 | 为什么要它 | 占比 |
|---|---|---|---|
| **延续型 (Continuation)** | profile 与 session 一致，下一次点击延续既有口味 | 基线多数情形 | ~65% |
| **会话偏移 (Session-shift)** *（profile↔session 平衡）* | profile 主导类目 **≠** session 类目（这周口味在切换） | H2 的**冲突**情形——画像还可靠吗？ | ~23% |
| **冷启动 (Cold-start)** | 把 PROFILE 截断到最前 1–3 次点击 → 画像几乎为空 | H2 的**缺失**情形——没有画像可依赖，只能靠 session | ~12%（合成） |

> 这三类都**只构造「情况」**——不带任何 `<trust>` 标签。我们保证 SFT 集里**含有**冲突场景，
> 但「该信 profile 还是 session」这个决策**留给 RL**。

**3. 待定的设计选择——每个意图生成几条 query？（请大家发表意见）**

- **方案 A — 动态分配：** 让 policy 根据当下情形自行决定**每个意图分配几条 query**（突发新闻那
  周 → 少给 Personalized、多给 Zeitgeist）。
  - *优点：* 贴合真实需求；「判断可靠性 → 分配精力」是 H2 的自然延伸。
- **方案 B — 每意图等量 / 固定（当前实现）：** 每个意图恰好一条 query，永远四条。
  - *优点：* 简单；每个意图永远被覆盖（不会塌缩）；per-source recall 评测干净；RL 的 credit
    assignment 容易。
  - *缺点：* 即使某意图当下无关（如平静日的 Zeitgeist）也照样花等量预算——但它仍会产出一条
    （较弱的）query，而不是什么都不出。

**4. 为什么需要 `[INTENT]` 这个 token。** 在联合生成时，模型容易**漂向占主导的意图**、少产出
非主导的那些（Exploratory、Zeitgeist）——这正是我们要解决的**源塌缩 (source-collapse)** 失败。
把所有意图显式列在 `[INTENT]` 里，相当于一个**强制覆盖的清单**：它防止模型「忘记」我们要求多种
特定类型的意图，同时让调用方指定**要服务哪些**意图。（它是调用方设定的**输入**字段，不是模型自己
解码出来的，所以模型无法把它塌缩掉。）

---

# Worked Example — 一个 prompt → 四个意图（示意）

> **示意性例子**（不是逐行从数据集里拉的）。它用真实的 MIND 结构——真实的类目体系、真实的
> 2019 年 11 月事件窗口——来清楚展示监督信号链路。Query 是从每条点击的**类目 / 子类目**反向
> 构造的，**绝不用其标题**（防 reward-hacking）。展示两种粒度，由调用方设定的多样性 token
> `<div>` 控制。**模型未训练。**

## 场景设定

一位长期的**体育**读者，**这一周**（2019 年 11 月）开始点击突发新闻——一起校园枪击、弹劾听证。
他的长期画像写着*体育*，但当前 session 指向*时事*。在这一个时刻，我们要求 policy **一次性产出
全部四个意图**。

## 输入 — 一个联合 prompt

```
[PROFILE]
INTERESTS: NFL football, NBA basketball, soccer, sports analysis
SUMMARY: A dedicated sports fan who follows pro football, basketball, and soccer.

[SESSION]
- [news] Santa Clarita high-school shooting: what we know
- [news] Impeachment hearings: live updates
- [news] Veterans Day events across the country

[CONTEXT]
TRENDING: Top trending categories: news, tv, sports. Trending stories: "Rip Taylor dies at 84"; ...
ZEITGEIST: Burst events today: Santa Clarita shooting (12x); impeachment hearing (8x); Veterans Day (5x)

[INTENT] Personalized, Exploratory, Trending, Zeitgeist
[DIV] <div:0.8>   ← 调用方设定的多样性旋钮（0.8 = 宽，0.2 = 聚焦）
```

## 四个潜在 ground truth → 四条 query

每个意图都有它自己的**真实留出点击 (held-out click)**（行为信号）。policy 要**每个意图产出一条
query**，每条 query 都从该点击的**类目**构造——绝不用标题。下面展示**同一条 query 的两种粒度**，
由调用方设定的**多样性 token `<div:d>`** 控制：

- **`<div:0.8>` — 宽**（高检索多样性 / ILD）：宽泛的、类目级 query。
- **`<div:0.2>` — 聚焦**（低 ILD）：更紧的、子类目级 query。

| 意图 | 潜在 ground-truth 点击 | `<div:0.8>` 宽 query | `<div:0.2>` 聚焦 query |
|---|---|---|---|
| **Personalized**（个性化） | `[sports / football_nfl]` "NFL Week 11: Ravens dismantle the Texans" | `the latest sports coverage` | `NFL football game recaps and analysis` |
| **Exploratory**（探索） | `[health / wellness]` "A simple habit that improves sleep, backed by science" | `discover health and wellness beyond my usual reading` | `science-backed sleep and wellness habits` |
| **Trending**（热门） | `[tv / celebrity]` "Rip Taylor, beloved comedian, dies at 84" | `what everyone is reading in entertainment` | `celebrity obituaries and tributes today` |
| **Zeitgeist**（时事）◄ | `[news / newscrime]` "Santa Clarita shooting: a follow-up on the victims" | **`breaking news developments happening now`** | **`breaking crime and public-safety updates`** |

> **`<div>` 起什么作用：** 同一个意图、同一个输入，只动多样性旋钮。高 `<div>` 撒大网（覆盖好）；
> 低 `<div>` 收窄到具体一小块（精度好）。一个训练好的 policy 在推理时就能扫出整条
> relevance–diversity 前沿，**无需为每个档位重训**。两列都停在类目 / 子类目级——query **绝不**
> 出现具体实体名（"Santa Clarita"），那会泄露答案、诱发 reward-hacking。
>
> *（`<div>` = H3，多样性控制 token。在当前 proposal 里它位于 **Extensions / future work**；
> 这里只是用来示意「粗↔细」这个旋钮。SFT 的标签本身就是宽泛的类目级 query；聚焦版是低 `<div>`
> 条件下应当瞄准的目标。）*

## 这例子到底想说明什么

- **H1（多意图）：** 一个 prompt、四条 query，各服务一个不同的需求。Exploratory query 故意跨出
  体育画像（→ 健康），Zeitgeist query 抓住这周的事件——这两条点击都是单目标「预测下一个 item」
  模型会抹掉的，因为它只会延续占主导的画像（体育）。
- **H2（信谁）：** 画像说体育，但 session + zeitgeist 说时事。Zeitgeist query 跟着当下走、而不是
  过时的画像。

> **一句话上幻灯片：** *单目标 = 更多同质内容（体育）；多意图 = 给「探索」和「当下在发生什么」各
> 留一个专属槽位，每一个都锚定在一条真实点击上。*
