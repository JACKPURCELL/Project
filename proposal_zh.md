# 基于强化学习的多意图并行 Query 生成

> 组内讨论稿。状态：✅ 已验证 · 🔶 已设计待实现。
> 本版重定位：研究问题深化为"单目标 next-item → 多意图并行"；在 GPT4Rec→Rec-R1 谱系上定位；solution 细节移至内部 report（v5）。

---

## Introduction / Motivation

一个人，同一个晚上，可能想要好几样不同的东西：重温熟悉的题材、发现没看过的新东西、顺着一条新闻看下去、看看大家在追什么。**这些意图同时存在、彼此拉扯。** 而多数个性化系统用一份离线算好的画像来服务所有这些意图；即便是用多兴趣表示或实时信号的系统，也仍把推荐建模成**单一目标**（预测下一个交互项），并未真正为并存的多意图分别服务。

> **研究问题：能否把个性化检索从"单目标"（预测下一个交互项）扩展为"多意图并行生成"——为并存的多个意图各自服务，而不是压成一个目标？**

**为什么超越单个产品。** 同样的张力出现在多个场景：新闻里是时事/热点 vs 一贯口味，电商里是复购 vs 跨品类探索，音乐里是常听风格 vs 发现新歌手。意图的*种类*随领域变，但"单目标服务不了并存多意图"是任何个性化检索场景共有的问题。

**这条线在做什么（从用户历史生成 query 去检索 item，逐步演进）：**

- **GPT4Rec（Amazon, 2023）** —— 开创"生成 query 再检索"范式。把用户历史的 item 标题喂给 GPT-2，beam search 生成多条"假设性搜索 query"，再检索商品。
  - 局限：多条 query 来自 beam search，无明确语义、彼此易冗余；且仍是为"预测下一个真实 item"这一单目标服务。
- **GLoSS（2025）** —— 沿用"生成 query 再检索"，把检索器升级为 **dense 语义检索**（按语义相似度召回，不要求词面重叠）。生成器用 LoRA 微调的 LLaMA-3。
  - 局限：检索更强了，但任务仍是单目标，目标永远是"预测用户真实的下一个 item"。
- **Rec-R1（2025，头号对标）** —— 加 **RL 闭环**：检索 metric（NDCG/Recall）当 reward，GRPO 优化生成器。证明 RL 能超过 GPT-4o 的 zero-shot 生成且不损通用能力。**"用 RL 生成 query 做推荐"到此已成熟，所以这不是我们的卖点。**
  - 局限：单 query / 单意图；无 session 冲突处理；无可控多样性；目标仍是"下一个真实 item"，做不出超出历史的探索/时事意图。

**另一条线 multi-interest（kNN-Embed 等）** —— 用多向量表示一个用户。但这些向量是从历史**聚类**出的已知口味子类，**latent、不可解释**，且**聚不出"超出历史"的探索/时事意图**。

### 真正的空白

整条生成式检索线（GPT4Rec/GLoSS/Rec-R1）**全是"预测下一个真实交互项"的单目标** —— 无任何多意图概念。把用户并存的多种意图压进一个目标，系统只学到最主导的那个（几乎总是延续既有偏好），其余被**结构性抹掉**：本该带你发现新内容的入口，只会给你已知偏好的近邻。multi-interest 虽用多向量，但**不可解释、且困在已知偏好内**。**我们是第一个把个性化检索建模成「多意图并行、可解释的 NL query 生成」。**

**证据：多意图在真实数据里大量并存，不是假想问题。** 我们在 MIND（新闻）上挖掘真实用户点击，四种意图都大量存在（严格无未来泄露）：

| 意图 | Personalized | Trending | Exploratory | Zeitgeist |
|---|---|---|---|---|
| 真实 target 实例 | 130,962 | 118,903 | 73,734 | 42,415 |

即便最稀疏的 Zeitgeist 也有 4 万+。用户**确实**在并行表达多种意图 —— 把它们压成单目标，丢的是真实需求，不是臆想。


### 于是两个失败（恰好对应 H1、H2）

把多意图压进一个目标（单一扁平 query，或直接预测下一 item），后果：

1. **源身份被抹平**（→ H1）—— 共享同一目标，本该探索的只能召回已知口味近邻。
2. **画像不可靠时无法应对**（→ H2）—— 长期画像与当前上下文可能冲突，或画像本身稀疏缺失（冷启动）；现有个性化系统普遍**无条件信任画像**，既无从判断长期偏好与当前上下文哪个更可靠，也无从据此调整对各意图投入的检索资源。"该不该相信自己对用户的已有认知"这个决策，现有做法根本无法表达。

**核心矛盾：单一目标服务不了并存的多意图。这正是下面三个假设要解决的。**

---

## Hypotheses

> 用 RL 生成 query 做推荐是成熟范式（Rec-R1），**非卖点**。贡献在任务定义 + 多意图带来的两个新问题。

- **H1（主，任务重定义）** —— 把个性化检索从单一目标（预测下一个交互项）扩展为**为并存的多个意图并行生成检索 query**。假设：显式拆分意图，能服务到被单目标抹掉的非主导意图。关键证据：**意图区分度**（多条 query 对应不同意图，不坍缩）。预期胜过单目标生成、模板、扁平检索。
- **H2（最具新意，意图冲突）** —— 当长期偏好与当前上下文冲突、或长期偏好缺失/过时时，模型应学会**判断二者的可靠性，并据此动态调整对每个意图投入的检索资源**。这是任何个性化检索都面临的"信先验还是信当下"问题，统一涵盖 staleness / cold-start / 偏好切换。
- **H3（可控）** —— 单个 policy 通过一个控制信号，在推理时遍历相关性-多样性的权衡，无需为每种偏好重训。

**三个差异化贡献：**

| | 层面 | 差异点 |
|---|---|---|
| **H1** | 任务 | 单目标 → 多意图并行（整条线没人做） |
| **H2** | 机制（最锋利） | 把画像当"不确定输入"、用行为 reward 在 session 冲突时动态降权 + 调配额。Rec-R1 自承"纯历史预测下一 item 难"，H2 正面回应 |
| **H3** | 控制 | 单 policy 扫 relevance-diversity Pareto（没人做可控多样性） |

**可部署** —— ≤2B policy + 冻结 retriever；reward 是离线 recall，无需人工标注、无需上线实验。

---

## Method（概要，机制细节见 report）

一个 prompt 接口，一个 ≤2B 小模型，每次针对一个意图生成一条 query。H1/H2/H3 = 同一接口的三个字段。

```
[PROFILE]            长期画像                   ← 用户级
[SESSION]            当前会话近期点击           ← 用户级（H2 靠它）
[DIVERSITY]          多样性档位 <div:0.3>       ← 调用方指定（H3 靠它）
[TRENDING/ZEITGEIST] 全局热点/事件（预计算）    ← 时间级
[SOURCE]             当前要服务的意图           ← 决定生成哪种 query
   ↓  生成一条自然语言检索 query
```

- **H1 多意图** —— 每意图各生成一条、各自检索，reward = 该源 recall。以内容发现为例，意图源可实例化为 **Personalized**（一贯口味）、**Exploratory**（陌生领域）、**Trending**（大众在看什么）、**Zeitgeist**（现实事件/热点，新闻类特有）；不同意图读不同字段：个性化/探索靠 PROFILE+SESSION，热点/时事必须靠外部 CONTEXT（时变事实，画像推不出）。
- **H2 冲突信谁** —— PROFILE 与 SESSION 都在输入，模型用 attention 自行权衡，**不需要额外 token、也不需要"该信谁"的标注**。冲突时偏 SESSION 检索更准，RL 自然奖上去 → 学会"冲突信当下、一致靠历史"。*可证伪预测*：效果集中在个性化/探索，热点/时事几乎不变。
- **H3 可控多样性** —— `<div>` 作输入，训练时扫不同档位并奖励"结果发散度贴近档位"。一个模型覆盖整条曲线。
- 为什么 H2 不要 token 而 H3 要：信画像/会话能从已有字段推出；"要多发散"推不出，必须显式给。

---

## Worked Example：我们 vs Rec-R1（真实数据，生成为示意）

> 数据来自 MIND-small / Amazon Beauty 的真实结构（category 体系、真实事件、真实品类）。**生成的 query 为 illustrative（模型未训练），用于说明范式差别，非实测输出。**

### Example 1 — MIND（突出 H2：意图冲突时该信谁）

一个长期看体育的用户，**当周**（2019-11，真实事件窗口）连续点了枪击案和弹劾听证的报道。

```
[PROFILE]  长期：NFL、NBA、足球（体育迷）
[SESSION]  本周点击：Santa Clarita 高中枪击案 · 弹劾听证直播 · 退伍军人节
[真实 target click] 一条枪击案后续报道（category: news，不在历史里）
```

| | 生成的 query（illustrative） | 问题 / 效果 |
|---|---|---|
| **Rec-R1**（单目标） | `"NFL highlights and NBA trade rumors"` | 锁死在历史口味。当周用户其实在追突发新闻，但单目标只会延续体育 → **miss 掉真实 target** |
| **我们**（多意图 + H2） | Personalized: `"NFL week 10 recap"`<br>Exploratory: `"in-depth political investigations"`<br>Trending: `"most-read stories today"`<br>**Zeitgeist: `"Santa Clarita school shooting updates"`** | Zeitgeist 源抓住当周事件；**H2 察觉 session（突发新闻）与 profile（体育）冲突，对该意图降权体育、信任当下** → 命中 target |

**一句话**：单目标把用户钉在历史画像上；我们的 Zeitgeist 源 + H2 让"这周在追什么"压过"一贯爱什么"。

### Example 2 — Amazon Beauty（突出 H1：多意图 vs 单意图）

一个常买口红/粉底的用户。

```
[PROFILE]  历史购买：哑光口红、粉底液、遮瑕（彩妆，偏脸部）
[真实 target] 下一笔购买：一支眼影盘（category: eyeshadow，历史没买过 → 探索性）
```

| | 生成的 query（illustrative） | 问题 / 效果 |
|---|---|---|
| **Rec-R1**（单目标） | `"matte lipstick and liquid foundation"` | 延续已买品类。眼影是用户没碰过的新品类，单目标**召不回**（它只会推更多口红/粉底） |
| **我们**（多意图） | Personalized: `"long-wear matte lipstick"`<br>**Exploratory: `"eyeshadow palettes for beginners"`**<br>Trending: `"best-selling beauty this month"` | Exploratory 源主动跨出脸部彩妆 → 命中眼影 target；同时不丢个性化 |

**一句话**：单目标只会给"更多同类"；多意图里专门有一条负责"跨出舒适区"，正好接住探索性购买。

> 两个 example 的共同点：**单目标 = 历史的近邻；多意图 = 显式留出探索/时事的位置**。这正是 H1（拆意图）和 H2（冲突时信当下）要证的事。

---

## Training Plan（概要）

- **模型** —— Generator: Qwen3.5-2B；Retriever: BGE-base-en-v1.5，冻结。
- **训练** —— GRPO 直接优化检索 recall（沿用 Rec-R1）。无 reward model、无人工标注。
  - *为什么用 RL*：监督是间接的——想优化的是生成的 query，但只能观测到用户对 item 的行为，两者隔着一个检索器，无法直接监督。RL 用检索结果当 reward，恰好做这个跨检索器的 credit assignment。
- **SFT warm start** —— RL 前先用伪标签做 SFT 热启（从 target 反向构造 query：取该源 target 抽类目级共性，过 recall 筛选保质量），给 RL 一个非 0 起点。
- 超参/算力/稳定性技巧 → report。

---

## Datasets

- **MIND（新闻）—— 主战场。** 唯一能完整实例化 4 源、源区分度高（Week 1-2 已验证 Zeitgeist 能还原真实事件）。核心 claim + H2 + H3 在此验证。
- **Amazon（Beauty/Toys/Sports）—— 副战场。** 该线（GPT4Rec/GLoSS/Rec-R1）标准数据集 → 直接对比、蹭 baseline，证"换领域换源仍成立"。
- **KuaiRand —— 可选。** 随机曝光做探索意图的无偏验证。

> MIND 证"新"，Amazon 证"稳 + 普适"。

---

## 数据处理与源构造（概要）

**核心：源不是数据集自带标签，是从行为日志按规则构造的** —— 同一方法、不同领域、不同源。这就是"源是实例化、非固定假设"的落地。

| 源 | MIND（新闻，主） | Amazon（电商，副） |
|---|---|---|
| Personalized | 历史偏好命中 ✅ | 历史偏好命中 ✅ |
| Exploratory | 历史外新类目 ✅ | 历史外新类目 ✅ |
| Trending | 全局热点 ✅ 强 | 时间窗口热销 ⚠️ 弱 |
| Zeitgeist | 事件 burst ✅ | ❌ 无对应物 |

> 具体规则、连续 novelty、采样策略 → report。诚实声明：电商仅 ~2.5 个可区分源（无 Zeitgeist、Trending 弱），故核心 claim 放区分度高的 MIND。

---

## 已完成 — Week 1-2 ✅（降风险）

MIND-small（5万用户、15.7万 impression、6 天）上搭建并验证完整数据管线。**未训练任何模型** —— 只证监督信号存在。

**1. 四源真实可挖。** 严格无未来泄露下，每源 ground-truth 远超训练所需（~5–10K）的 **4–26 倍**：

| 源 | target 实例 | 有信号 impression | 覆盖 |
|---|---|---|---|
| Personalized | 130,962 | 97,053 | 63% |
| Trending | 118,903 | 99,245 | 63% |
| Exploratory | 73,734 | 62,248 | 40% |
| Zeitgeist | 42,415 | 38,975 | 27% |

**2. Zeitgeist 是真信号不是噪声。** 无监督 burst 还原当周真实新闻：Santa Clarita 枪击、弹劾听证、退伍军人节 —— 源定义抓到了真实意图。

**3. 问题真实（H1 动机）。** 扁平 profile 全库检索（现状做法）仅 **Recall@20 ≈ 0.02**。这是我们要补的 gap。*（候选内 rerank sanity check 确认接线正确：dense > BM25、Personalized > Exploratory。）*

**结论：信号存在、干净，现状明显弱。GO。**

---

## Evaluation

- **指标** —— Recall@K / NDCG@K（K=5,10），分源 + 聚合。对齐 RecSys 生成式检索线（GPT4Rec/GLoSS/Rec-R1），审稿人熟、有现成 baseline。
- **Baselines**（详细见 report）：
  - **B1 单表示检索** —— profile 编码成单向量直接 retrieve（对照"多意图 vs 单一扁平表示"）。
  - **B2 Rec-R1（单目标）** —— 它最自然的形态：生成一条信息丰富的 query。**公平控制**：所有方法最终都返回同样 top-K，在同一结果预算下比 recall（堵住"你查得多才赢"）。分源对比能直接看出单目标在探索/时事意图上的缺失。
- **辅助指标 — LLM judge（secondary，不替代 recall）** —— recall 测不到"是否真的区分意图"，用 LLM judge 佐证三点：4 条 query 的**意图区分度**、**可读性**、Exploratory 的**真实探索性**（而非伪装的个性化）。明确只作辅助：judge 评不了检索命中，且绝不与 reward 用同一 judge（防循环论证）。
- **检索范围（重要）** —— 不做全库 retrieve（曝光偏差把绝对 recall 压到 0.02）。用候选内 rerank / 受控候选池（真实候选 + 采样负样本）。探索意图额外用 KuaiRand 随机曝光做无偏验证。
- **H1** —— Ours vs B1 / B2。成功 = 整体更优 + 探索意图不被抹掉 + 源区分度清晰。
- **H2** —— 分桶报告（聚合会掩盖 H2，~80% 是延续型）：

| 桶 | 期望 |
|---|---|
| 延续型（~80%） | 基本持平 |
| 会话切换 | **H2 提升** |
| cold-start（截断历史） | **H2 提升** |

  关键证据 = **−session ablation**：去掉会话字段在切换/cold-start 桶掉得最狠 → 定位因果贡献。
- **H3** —— 扫档位，画 (Recall, 多样性) Pareto，看 follow error 随训练下降。
- **诚实标准** —— 不要求探索/时事绝对值追上个性化；成功 = 相对各源自己 baseline 提升 + 更高 novelty。

---

## TODO

- **Cold-start / 会话切换子集构造（服务 H2）** —— 自然 cold-start 仅 ~2% 用户 → 合成（截断历史留前 1–3 点击，后续点击当 target；筛历史≠会话类目的切换样本）。依赖待定的 H2 会话数据方案，定了再构造。
