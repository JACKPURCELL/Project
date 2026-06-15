# 基于强化学习的个性化多意图 Query 生成

> 一份关于个性化检索的提案：让系统为用户同时存在的多个意图各自生成一条 query 来服务，在公开数据集（MIND、Amazon Reviews、KuaiRand）上验证。

---

## Introduction

现代个性化系统把推荐建模成**一个单一目标** —— 预测用户的下一个交互项。用一份离线算好的画像、朝一个目标优化，去服务用户的全部需求。

但用户的需求不是单一的。**一个人，同一个晚上，可能想要好几样不同的东西**：重温熟悉的题材、发现没看过的新东西、顺着一条新闻看下去、看看大家在追什么。这些意图**同时存在、彼此拉扯**。把它们压进一个目标，系统只会学到最主导的那个（几乎总是延续既有偏好），其余被结构性地忽略。

这不是某个领域的特例。**同样的张力出现在每个领域**：新闻里是时事/热点 vs 一贯口味，电商里是复购 vs 跨品类探索，音乐里是常听风格 vs 发现新歌手。意图的*种类*随领域变，但"单一目标服务不了并存的多意图"是任何个性化检索都有的结构性局限。

> **研究问题：个性化检索能否为用户并存的多个意图分别服务，而不是把它们压成一个目标？**

---

## Related Work

最接近的一条线 —— **从用户历史生成检索 query** —— 近年快速成熟，但始终锁死在单一目标上。"为推荐服务用户兴趣（用生成文本、或学到的向量）"按方式分四条路线：

- **路线一 Prompting（不训练）** —— prompt LLM 生成 profile/query，如 [LLM-REC](https://arxiv.org/abs/2307.15780)（2023，扩写 item 描述）、[ONCE](https://arxiv.org/abs/2305.06566)（2023，总结历史成 profile）。
  - *gap*：模型本身不学习，只靠提示词，所以好不好全凭运气，没有针对"推得准不准"去优化。
- **路线二 SFT（监督微调）** —— 如 [GenUP](https://arxiv.org/abs/2410.20643)（2024，生成 NL profile 后微调做 POI 推荐）。
  - *gap*：SFT 确实在学，但只是模仿训练标签；它得不到"结果检索得好不好"的反馈，因此无法超越标签本身。
- **路线三 RL / 偏好对齐（用"推得准不准"当反馈来训）← 我们在这条** —— 让模型根据推荐效果好坏自我改进，突破 SFT 的上限：
  - [GPT4Rec](https://arxiv.org/abs/2304.03879)（2023）开创"生成 query 再检索"；[GLoSS](https://arxiv.org/abs/2506.01910)（2025）把检索升级为 dense 语义检索。
  - [Rec-R1](https://arxiv.org/abs/2503.24289)（2025）用检索命中率当奖励、强化学习闭环训练，生成一条 query、瞄准"预测下一个 item"。
  - [LangPTune](https://arxiv.org/abs/2410.18870)（2024）/ [LettinGo](https://arxiv.org/abs/2506.18309)（2025）同样用 RL/DPO 训练，但生成的是用户**画像**（非 query），按推荐效果打分。
  - *gap*：无论生成 query 还是画像，都只产出**一条**、只盯着**一个**目标——猜中用户下一个会点/买的那个 item。
- **路线四 Multi-interest（学到的向量，不是生成文本）** —— 用多个向量表示一个用户的多种兴趣，如 [kNN-Embed](https://arxiv.org/abs/2205.06205)（2022，把单向量拆成"聚类混合"）、[GPR4DUR](https://arxiv.org/abs/2310.20091)（NeurIPS 2024，在 item 向量空间上学一张带不确定性的密度图、用不确定性驱动探索）。
  - *gap*：表示是 latent 的（向量空间里的隐式表示，不具可解释性），且只能抓用户已经表现过的口味。即便较新方法用不确定性驱动"探索"，那也是在用户**已知**兴趣内试探，而非生成真正超出历史的意图（没接触过的新领域、或当下正在发生的事）。

**共同盲区：** 四条路线、所有工作，都只生成**一条** query/画像（或从历史聚类出的向量）、服务**一个**目标。即便有的生成多条、或追求"多样"，那也只是把同一个目标说得更全，**不是为用户同时存在的不同意图分别服务**。

---

## Problem Statement

**多意图在真实数据里大量并存，且跨领域成立。** 挖掘真实用户点击（严格无未来泄露），每种意图在新闻数据集（MIND）和电商数据集（Amazon Beauty）上都大量存在，远超训练所需：

| 真实 target 实例 | Personalized | Exploratory | Trending | Zeitgeist |
|---|---|---|---|---|
| **MIND**（新闻） | 130,962 | 73,734 | 118,903 | 42,415 |
| **Amazon Beauty**（电商） | 117,083 | 583,152 | 112,411 | — （无对应物） |

意图的种类随领域变（电商无 Zeitgeist），但多意图并存是共性。在 Amazon 上，**Trending 与 Personalized 仅 13% 重叠** —— 即 ~87% 的热销购买并非用户历史品类，证明"当下热门"是独立于"一贯偏好"的真实意图，不是大众口味的退化。把这些意图压成单目标，丢的是真实需求。

**把多意图压进一个目标，有两个失败：**

1. **源身份被抹平。** 共享同一目标，本该探索的只能召回已知偏好近邻。
2. **画像不可靠时无法应对。** 画像可能在两种情况下失效，而系统两种都处理不了：
   - *冲突*：长期画像与当前上下文指向不同意图（口味切换、流失用户回归）。
   - *缺失*：画像稀疏或没有（冷启动）。
   - 两种情况下，现有系统都无条件信任画像，既无从判断长期偏好与当前上下文哪个更可靠，也无从据此调配各意图的检索资源。"该不该相信自己对用户的已有认知"这个决策，现有做法根本无法表达。

**核心矛盾：单一目标服务不了并存的多意图。这正是下面三个假设要解决的。**

---

## Hypotheses

为解决这个问题，我们假设：**为每个意图分别生成检索 query，能让系统服务并存的多个意图、而不抹掉其中非主导的那些。**（用 RL 生成 query 做推荐本身已成熟，见 Rec-R1；贡献在于这个任务重定义 + 多意图带来的新冲突问题。）具体地：

- **H1（多意图，每意图各生成一条 query）** —— 这一点对会被单目标抹掉的非主导意图（如探索）同样成立。由**意图区分度**证明：分意图生成的多条 query 检索到的确实是不同意图，而非坍缩成一个。
- **H2（每条 query 信画像还是信会话）** —— 当长期画像与当前上下文指向不同意图（或画像过时/缺失）时，模型应学会**对每条 query，判断该以画像为依据还是以当前会话为依据**。这是任何个性化检索都面临的"信先验还是信当下"问题，统一涵盖 staleness / cold-start / 偏好切换。由分桶评测 + session ablation 证明（见 Evaluation Plan）。

**两个差异化贡献：**

| | 层面 | 差异点 |
|---|---|---|
| **H1** | 任务 | 单目标 → 多意图（每意图各生成一条 query；整条线没人做） |
| **H2** | 机制 | 把画像当"不确定输入"、用行为 reward 在冲突时动态降权。Rec-R1 自承"纯历史预测下一 item 难"，H2 正面回应 |

---

## Proposed Approach（方法）

一个 prompt 接口，一个 ≤2B policy，**为每个意图分别生成检索 query** —— 同一个 policy 产出所有意图的 query。两个贡献都作为接口的输入字段承载：

```
[PROFILE]    长期画像                ← 用户级
[SESSION]    本次会话的近期行为      ← 用户级（H2 读它）
[CONTEXT]    外部、时变的信号        ← 时间级（预计算、共享）
[INTENT]     要服务的意图集合        ← 每个意图分别生成 query
   ↓  一个 policy → 按意图分别生成的多条自然语言检索 query
```

意图集合是**设定的参数，不是方法的一部分**。在我们的内容发现实例里它是四个（Personalized/Exploratory/Trending/Zeitgeist，见 Worked Example），但换任何意图集合，架构不变。

- **H1（多意图）** —— policy 为每个意图分别产出 query、各自检索、各自用自己的 recall 当 reward。不同意图读取不同字段（例如外部 CONTEXT 承载画像推不出的时变事实）。*生成方式可以是**逐意图**（每意图一次 forward，干净独立），也可以是**联合 autoregressive**（多条在一次前向里生成、后面的 query 能看到前面的，从根上抑制重复）；这是一个留作 ablation 的设计选择。*
- **H2（冲突信谁）** —— PROFILE 与 SESSION 都在输入里，模型用 attention 自行权衡，**不需要额外 token、也不需要标注**。两者冲突时，以 SESSION 为依据检索更准，RL 自然奖上去，模型学会"冲突信当下、一致靠历史"。*可证伪预测*：效果集中在由画像驱动的意图上，由 context 驱动的意图几乎不变。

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

---

## Datasets

用两个领域，各有特定作用；意图都是从行为日志按规则构造（非数据集标签），同一套方法在每个领域实例化出领域适配的意图集。

- **MIND（新闻），主战场。** 标准新闻推荐 benchmark（百万用户、带时间戳与实体的点击日志）。相关性在于：这是唯一能自然构造全部四种内容发现意图（含时效/事件型的 Trending、Zeitgeist）的设定；核心 claim、H1、H2 在此验证。
- **Amazon Reviews（Beauty/Toys/Sports），副战场。** 这条线（GPT4Rec/GLoSS/Rec-R1）的标准 benchmark，可直接对比、用现成 baseline。相关性在于检验普适性：一个不同领域、更小的意图集（Personalized/Exploratory/Trending；无 Zeitgeist），方法应同样成立。
- **KuaiRand，用于探索意图。** 标准日志压制探索（系统本就少推），所以探索 recall 处处被低估。KuaiRand 的随机曝光子集是**唯一的无偏探索 ground-truth**，专门用来验证这个意图。

**意图构造（按领域）：**

| 意图 | MIND（新闻） | Amazon（电商） |
|---|---|---|
| Personalized | 命中历史偏好 | 命中历史偏好 |
| Exploratory | 历史之外的新类目 | 历史之外的新类目 |
| Trending | 全局热点（强） | 前 7 天热销（可用；与 P 重叠 13%） |
| Zeitgeist | 实体 burst（事件） | 无对应物 |

> Amazon 可干净构造三个意图（无 Zeitgeist）；核心 claim 放在意图集完整的 MIND。

---

## Evaluation Plan

**1. 指标。** 分意图 + 聚合报告；前两项对齐 RecSys 生成式检索线（GPT4Rec/GLoSS/Rec-R1），结果可比。
- **Recall@K**（K=5,10）：检索结果是否覆盖了用户真实的 target？
- **NDCG@K**（K=5,10）：命中的是否排在靠前位置？
- **LLM-judge**（辅助）：补 recall 测不到的——多条 query 是否真是不同意图（而非近似重复）、探索意图的 query 是否真探索（而非伪装的个性化）。仅作辅助，且绝不与任何 reward 用同一 judge，以防循环评估。

**2. Baselines。**
- **B1 单表示检索** —— profile 编码成一个向量直接 retrieve（单一扁平表示）。
- **B2 单目标生成（Rec-R1）** —— 它的自然形态，一条信息丰富的 query。
- **B3 prompt 工程的多意图** —— 直接 prompt 现成 LLM 每个意图各出一条 query，不训练。用来隔离"**训练**多意图 policy"相对"仅仅**要求**多条 query"的价值。
- *公平控制*：所有方法最终返回同样 top-K，在同一结果预算下比较（而非"我们查得多"）。

**3. 评测设置。** 检索协议按每个数据集的领域标准来，与 Rec-R1 的分任务设置一致：
- **Amazon（电商）：** 全库检索（在全部 item 上 retrieve），leave-one-out，对齐领域标准（GPT4Rec/GLoSS/Rec-R1/TIGER），结果直接可比。
- **MIND（新闻）：** 用受控候选池（真实候选 + 采样负样本）而非全库检索。新闻日志上全库 recall 被曝光偏差主导（没曝光过的 item 算 miss、把绝对 recall 压垮），候选池才能给出有意义的信号。
- 探索意图的候选被曝光偏差压制最严重，因此额外在 KuaiRand 的无偏随机曝光子集上评测。

**4. 分假设检验。**
- **H1：** Ours vs B1 / B2 / B3，聚合 + 分意图。成功 = 整体更优 + 探索意图不被抹掉 + 意图区分度清晰。
- **H2：** 分桶评测（聚合会掩盖它，~80% 是延续型）：

  | 桶 | 期望 |
  |---|---|
  | 延续型（~80%） | 基本持平 |
  | 会话切换 | **H2 提升** |
  | cold-start（截断历史） | **H2 提升** |

  因果证据来自 **−session ablation**：去掉会话字段应在切换/cold-start 桶掉得最狠。

**成功标准。** 不要求探索/时事在绝对 recall 上追上个性化（其信号更稀疏、受曝光偏差）；成功 = 相对各意图自己 baseline 的提升 + 更高检索 novelty。

---

## Preliminary Findings — 初步发现

MIND-small（5万用户、15.7万 impression、6 天）上搭建并验证完整数据管线。**未训练任何模型** —— 只证监督信号存在、管线跑通。

**1. 各源可大规模挖出。** 严格无未来泄露下，每种意图的 ground-truth 都远超训练所需（Problem Statement 里的分源数量，是所需 ~5–10K 的 4–26 倍），且各源的 impression 覆盖率已确认。

**2. Zeitgeist 是真信号不是噪声。** 无监督 burst 还原当周真实新闻：Santa Clarita 枪击、弹劾听证、退伍军人节。源定义抓到了真实意图。

**3. 现状偏弱。** 扁平 profile + 全库检索（现状做法）的 recall 很低，印证了我们要补的 gap。

**4. 管线跨域可跑。** 同一套构造在 Amazon Beauty 上跑通，产出 train-ready 宽表（72.9 万样本，含 profile/session/三源标签），证明方法不绑定单一领域。*（H2 主证据仍留 MIND：Amazon 是评论数据，缺真实浏览 session。）*

**结论：监督信号已存在、管线在两个领域上验证通过，可以开始训练。**

---

## TODO

- **Cold-start / 会话切换子集构造（服务 H2）** —— 自然 cold-start 仅 ~2% 用户 → 合成（截断历史留前 1–3 点击，后续点击当 target；筛历史≠会话类目的切换样本）。依赖待定的 H2 会话数据方案，定了再构造。

---

## Timeline（16 周，2026/6/1 – 9/20）

两个硬节点：midterm（第 9 周，7/27 – 8/2）和 final present + paper（第 16 周，9/14 – 20）。Amazon 全程与 MIND 并行（共用一套代码），不单设 Amazon 阶段。

**Phase 1 · 第 1-4 周 · 6/1 – 6/28 · 搭建 + H1 端到端**
- 第 1-2 周（已完成）：MIND 与 Amazon 的数据管线、源已验证。
- 第 3 周：SFT 数据 + 训练框架就绪（覆盖两个数据集）；构造 cold-start / profile-session 平衡的训练样本。
- 第 4 周：SFT 热启 + SFT 在 MIND 跑通完整闭环（生成 → 检索 → recall）。

**Phase 2 · 第 5-9 周 · 6/29 – 8/2 · 打磨 H1 + 设计 RL**
- 第 5 周：首批 SFT 数字 vs B1/B3。
- 第 6-7 周（ACL 出差 7/6-8）：tune SFT 热启、加 B2 baseline、分意图结果；H1 也在 Amazon 上跑。
- 第 8 周：设计 reward + 完整 RL 方案（GRPO）；定稿干净的故事 + slides。
- **第 9 周（7/27 – 8/2，midterm）：present 能跑的 H1（两个领域）+ 完整的 RL/reward 方案。**

**Phase 3 · 第 9-12 周 · 7/27 – 8/23 · RL + H2**
- 第 9-10 周：RL 训练（GRPO）于 SFT 模型；调稳、超过纯 SFT。
- 第 10-11 周：继续评测 + −session ablation；核心新结果。
- 第 12 周：补任何拖延的、整理结果。

**Phase 4 · 第 12-16 周 · 8/17 – 9/20 · 实验 + paper**
- 第 12-13 周：实验继续跑，同时 paper 草稿开始（并行）。
- 第 14 周：最后实验收尾；结果出一个填一个进 paper。
- 第 15-16 周（9/14 – 20）：打磨图表与 ablation、内部 review；final present + paper 完成。

> 注：ACL（出差 7/6-8）落在第 6 周；H1 和 H2 探查安排在此之前完成，使其落在最有缓冲的位置。Intro 与 Related Work 已写好（即本提案），paper 草稿可提前起步。

---

## Extensions（核心假设之外）

**可控多样性。** 一旦各意图分别生成，就可以用一个控制信号让调用方按需调节每个意图检索结果的发散程度（精准 ↔ 宽泛），在推理时遍历相关性-多样性的权衡、无需重训。这是一个有用的产品特性，不属于核心 claim，具体机制留作 future work。
