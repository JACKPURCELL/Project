# RL for Personalized Multi-Intent Query Generation — 系统设计与实测（终版，活文档）

> **本文是项目的 single source of truth**：读它即可了解**当前**系统的完整设计——研究定位、假设、
> 接口、目标构造、训练与评估方案、文献定位、以及已跑出的真实结果。本文描述"现在是什么"，不记录
> 版本演进；随系统迭代持续修改。背景过程稿（组会讨论、worked example、逐周进展）见 `updates_0616.md`
> / `updates_0623.md`。
>
> **当前一句话定位**：一个 ≤2B policy，在一个 user-moment 一次性为多个**并存意图**
> （Personalized / Exploratory / Trending / Zeitgeist）各生成系统内部使用的 **retrieval query**；
> 冻结检索器（MIND 先评 BM25 / BGE / hybrid）把 query 召回的点击当 reward，用 RL（GRPO）优化。
> 核心假设 **H1（多意图 union 覆盖显著高于任何单一
> 目标）已在 MIND-small 上经真实数据验证（~1.5×）**。

> **重要口径修正（2026-06-30）**：这里的 query 不是展示给用户的搜索句，而是推荐系统内部的召回表示。
> 它可以是自然语言，也可以是较长的 keyword/entity/category/subcategory 组合；目标是最大化 retriever recall。
> 因此 retriever 不必只用 semantic BGE，BM25 / fielded BM25 / hybrid 都是合理主线。MIND 文档表示应使用
> metadata-enriched text：`category + subcategory + title + abstract + entity_labels`（必要时做字段加权）。

---

## §0 Paper 故事线（写作时先读这节）

> 这节解决一个写作风险：**工程上有几十个细节（balance、质控、debias…），但 paper 的 contribution 必须能一句话说清。** 原则：**细节服务于 contribution，不与 contribution 并列。**

### 0.1 三个层次：贡献 / 方法 / 工程细节

| 层次 | 是什么 | paper 位置 | 是否突出 |
|---|---|---|---|
| **Contribution** | 别人没做过的核心新意 | Abstract / Intro / Title | ✅ 必须突出，**≤3 个** |
| **Method** | 实现 contribution 的技术设计 | Method section | 正常写 |
| **Engineering detail** | 让方法跑起来的质控/balance | Implementation / Appendix | ⚠️ 收进去，**别当卖点** |

**判断口诀**：本项目讨论过的 balance/质控（N/A vs 0、oversample、伪标签 recall 筛选、temporal debias…）**几乎全是第三层** —— 把它们从 contribution 列表里拿掉，paper 立刻清晰。

### 0.2 Contribution 收敛成 3 条（对应 H1/H2/H3）

> **C1 定位说明**："用 RL 生成 query 做推荐"已由 Rec-R1（2025）实现（GRPO + 检索 metric reward），因此 **C1 不在 RL 这一手段上**，而落在"任务定义"层面。详见 §D。

> **C1（主贡献，H1）**：把生成式推荐从 **"预测下一个真实 item"的单目标**，重定义为 **多意图并行生成** —— 一个 ≤1B 模型为每个并存的意图源各生成一条 internal retrieval query，用 end-to-end retrieval recall 做 reward。**整条 RecSys 生成式检索线（GPT4Rec/GLoSS/Rec-R1）全是单目标 next-item，没人做多意图。** 关键证据是源区分度（4 条 query 检索内容确实对应 4 种意图，不坍缩）。RL/GRPO 只是实现手段（沿用 Rec-R1 范式），不是卖点。
>
> **C2（最差异化，H2）**：提出 **session-conditioned 的 profile 不确定性处理** —— policy 以当前 session 为条件，用 RL（behavioral reward）学会在 session 与长期 profile 矛盾时**动态降权过时 profile**，统一处理 staleness / cold-start / intent-shift。**几乎没人把 LLM-summarized profile 当作不确定输入、用行为 reward 来动态降权。** Rec-R1 自承"仅靠历史预测下一 item 在语言空间里很难"——C2 正面回应。机制见 §C.1（无额外 token，session 进 prompt + reward 塑造）。
>
> **C3（H3）**：一个调用方指定的 **diversity-control token `<div:·>`** 让单 policy 在推理时遍历整条 relevance-diversity Pareto frontier，无需重训。这条线上没人做可控多样性。机制见 §C.2。

**就这 3 条。** 所有 balance/质控细节都是"为了让 C1/C2/C3 的实验成立"，不是第 4、5、6 条贡献。

### 0.3 关键技巧：把"工程细节"重新框定为"为了诚实验证 contribution"

| 担心的"细节" | ❌ 别当贡献 | ✅ 重新框定为 |
|---|---|---|
| N/A vs 0 标注 | "我们提出 N/A 标注法" | reward 定义里一句话："为避免把'本次无此意图'误判为'query 差'，reward 区分 N/A 与 0" |
| Oversample 稀缺源 | "我们提出分层采样策略" | Implementation 一行："对长尾源 oversample" |
| Cold-start simulation | "我们提出冷启动构造法" | Evaluation setup："通过截断 history 构造受控 cold-start 子集" |
| 伪标签 recall 筛选 | "我们提出伪标签质控" | "SFT 数据通过 retrieval recall 自动筛选"（一句话 + appendix） |
| **分桶评估** | （不要单列一节） | **唯一值得稍微突出的** —— 它是 **C2 的证明手段本身**（见 0.4） |

**原则：细节进 Method 子句 / Implementation Details / Appendix，绝不进 contribution 列表。**

### 0.4 唯一值得升格的"细节"：分桶评估

C2（H2）的 claim 是"处理 cold-start / shift"，这个 claim **只能靠分桶评估证明** —— 只报聚合指标，C2 就是空的（会被占 80% 的延续型 session 主导稀释）。所以分桶评估不是杂细节，是 **C2 的证明手段**。但它仍写在 Experiments 的 setup 里，作为 **evaluation protocol**，不是"贡献"。

### 0.5 推荐的 paper 正文骨架

```
1. Intro          痛点(flat-profile 的 3 个病) → C1/C2/C3 三句话
2. Related Work   四路线(Prompting / SFT / RL / Multi-interest) + 共同盲区=我们空白
3. Method
   3.1 多源 query 生成 (C1)
   3.2 Session conditioning (C2)
   3.3 Diversity control token (C3)
   3.4 Reward 设计        ← N/A vs 0 在此一句话带过
   3.5 训练: SFT + GRPO   ← 伪标签 recall 筛选一句话
4. Experiments
   4.1 Setup            ← cold-start simulation / 分桶定义 / oversample 都在这(协议)
   4.2 H1: vs flat / template / multi-vector (聚合 + 分源)
   4.3 H2: 分桶报告 + -session ablation (C2 核心证据)
   4.4 H3: Pareto frontier 扫描
   4.5 Ablations: 联合 vs 独立生成 / SFT 必要性 / 各 reward 分量
5. Conclusion
```

**所有 balance 细节落在 3.4 / 3.5 / 4.1 这几个"基础设施"位置，不抢 C1/C2/C3 的戏。**

### 0.6 写作原则：细节越多，正文越要压缩

paper 正文只暴露"不写就无法复现 / 不写结果就不可信"的细节，其余进 Appendix。
- **正文写**：不写就复现不出来的（SFT 怎么筛、cold-start 怎么构造）；不写结果就不可信的（为什么聚合指标不能代表 H2 → 所以分桶）。
- **Appendix 写**：oversample 比例、归一化用 z-score、batch 各源配比。

**正文讲故事，Appendix 让人复现。**

### 0.7 Proposal 的叙事结构（与 proposal 同步）

> proposal（中英双版）按**三个独立 section**（Intro / Related Work / Problem Statement）组织。这里记录该结构，供 paper intro 复用。

**section 结构（三段各司其职）：**
```
## Introduction      ← 四步 arc，收在 research question，不放文献
   1. 结构性局限（单目标）
   2. 观察（多意图并存、彼此拉扯）
   3. 普适性（跨领域同张力）
   4. research question
## Related Work       ← 过渡句开头 + 四路线 + 每条 gap + 共同盲区收尾
   过渡句："最接近的一条线——从用户历史生成检索 query——快速成熟，但锁死在单目标"
   路线一 Prompting (LLM-REC/ONCE) · 路线二 SFT (GenUP) · 路线三 RL (GPT4Rec/GLoSS/Rec-R1/LangPTune/LettinGo) · 路线四 Multi-interest (kNN-Embed/GPR4DUR，向量非文本)
   每路线配 *gap*；结尾"共同盲区=我们空白"。所有代表均带核实过的 arxiv 链接。
## Problem Statement  ← 两域数据对照表（MIND 4 源 + Amazon 3 源，证明问题真实+跨域）+ 两个失败
## Hypotheses         ← H1/H2 + 两贡献表（H3 在末尾 Extensions 节）
## ... Proposed Approach / Worked Example / Training Plan / Datasets / Evaluation Plan / Preliminary Findings / TODO / Extensions
```
> 关键：Intro 只讲"为什么是真问题"（不碰文献）；Related Work 讲"别人到哪、缺什么"；Problem Statement 讲"机制 + 真实证据"。三段彼此独立：文献集中在 Related Work，数据集中在 Problem Statement，Intro 不碰文献。

**两个失败 ↔ 两个假设（严格对应，无游离项）：**
- **失败 1 源身份被抹平 → H1**：多意图共享一个目标，探索召回已知口味近邻。
- **失败 2 画像不可靠时无法应对 → H2**：冲突（口味切换/流失回归）或缺失（cold-start）都被无条件信任画像。**稀疏用户退化也属此条**（缺失也是"画像不可靠"的一种，H2 统一处理）。
- 注：H3 不对应失败，是额外的控制能力，不在 failure 列表里。

**H2 的范围：** H2 定为可验证的**"对每条 query，判断该以 profile 还是 session 为依据"**（内容变、数量不变），由分桶评测 + −session ablation 证明。H2 不扩成"调整各意图的 query 配额"——架构每次都生成 N 条，"重新分配什么"说不清、不可验证，故不纳入。

**"监督是间接的"放在 Training Plan**，作为"为什么用 RL"的理由（query→click 隔着 retriever，无法直接监督 → RL 用检索结果做跨检索器的 credit assignment），不放在面向一般听众的开场。

**Worked Example（真实数据 + illustrative 生成）：** MIND example 突出 H2（体育迷当周追 2019-11 真实事件 Santa Clarita 枪击/弹劾听证，Zeitgeist 源 + H2 命中）；Amazon Beauty example 突出 H1（口红用户买眼影，Exploratory 源接住，单目标召不回）。明确标注"模型未训练、生成为示意"。

**solution 部分的篇幅分配：** Method 保留 prompt 接口图；Training Plan/Reward 的超参与权重放在本 report，proposal 只留关键决策。proposal 的重心在前半（problem/motivation）。

**H3 状态：** H3 不在核心假设里，放在 proposal 末尾的 **Extensions 节**，定位为"可控多样性"这一 product feature，机制留 future work。理由：和多意图主线关系最弱、diversity 易与 Exploratory 混淆。核心 Hypotheses 只含 H1/H2。

---

## §C H2 与 H3 的具体方案

> 这一节给出两个机制的具体实现——**"H2 的 session 降权怎么实现"** 与 **"H3 的 diversity token 怎么注入/怎么训"**。
>
> **设计原则：H2 不引入额外 token。** prompt 里已有 `[PROFILE]` 和 `[SESSION]` 两个字段，policy 通过 attention 即可权衡两者，无需 `<rely>` 之类的显式表态 token——这类 token 不改变系统行为，只是为"可做因果干预实验"而引入的装置，却会带来 latent token 塌缩、伪标签、解析脆弱等风险（违反 §0「细节不与 contribution 并列」）。**H2 用最简实现：session 进 prompt，reward 自然塑造，分桶证明。** 而 H3 的 `<div>` token 是必需的——diversity 是**调用方指令**，无法从 prompt 其它字段推出，必须显式喂入。

### C.1 H2 = session-conditioning，reward 自然塑造（无新增 token、无新增机制）

**生成流程**：和 H1 完全一样的 per-source 生成，只是 prompt 里**带上 `[SESSION]` 字段**（当前 session 的近期点击）。policy 通过 attention 自行权衡 PROFILE 与 SESSION，直接解码 internal retrieval query。**没有任何额外的 token 或解码步骤。**

**为什么不需要显式机制就能学会降权**：
- reward（per-source recall）是用用户在**本 session 的真实点击**算的。
- 当 PROFILE 与 SESSION 矛盾时（口味正在切换），生成偏向 SESSION 的 query → 检索 recall 更高；偏向过时 PROFILE 的 query → recall 更低。
- GRPO 把高 recall 的行为奖上去 → **policy 自然学会"矛盾时偏 session、一致时靠 profile"**。这是 reward 直接塑造的涌现行为，**不需要我们手写规则、也不需要 policy 显式表态**。
- ⚠️ 关键前提：训练 batch 必须有**足够多的 shift / cold-start 样本**，否则 policy 见不到"该降权"的情形，学不出这个行为。→ 这正是 §B3-c oversample 的意义（它是 H2 能学成的**前提**，不是杂工程）。

**对哪些源影响最大（一个可证伪的预测）**："信 profile 还是 session"这件事对 4 个源敏感度本就不同——
- **Personalized**：影响最大（它就是"匹配口味"，gate 决定匹配*哪个*口味）。
- **Exploratory**：影响大且方向相反（探索 = 避开已知口味，session 改变了"已知"的基线）。
- **Trending / Zeitgeist**：影响小（主输入是外部 per-time context，profile/session 只做次要个性化）。
- → **H2 的效果应集中在 Personalized/Exploratory 两个 per-user 源上**；若 4 源效果一样反而提示 bug。这是个干净的可证伪预测。

**H2 的第二个表现 —— 意图间配额**：判断"画像 vs 会话哪个可靠"是因，它直接决定一个果——**给不同意图分配多少条 query**。球迷追新闻的那周，session 信号强、profile 失效 → 该少给 Personalized、多给 Zeitgeist。这不是新机制，是同一个"判断可靠性"能力的自然延伸：可靠性判断 → 既调单意图内部信谁（上文），也调意图之间的配额。实现上可由生成时各源的置信度/reward 期望驱动配额，细节待定。

**为什么这仍是 C2（与 LLM-TUP 的区别）**：LLM-TUP 把 short/long profile 做静态 attention 融合，是**监督式、固定权重**；我们用 **RL + 当前 session 真实点击当 reward**，让权衡**随场景动态变化并由行为信号驱动**——补的正是他们没做的"RL + 动态降权"这个 gap。贡献在"用行为 reward 学到动态 profile 降权"，不在任何特定 token。

### C.2 H3 = diversity token `<div>`（调用方指定的 Pareto 控制）

**生成流程**：`<div:d>` 作为**输入** prefix（由调用方给定，不是 policy 解码的），policy condition 在它上生成 query。

**怎么训出"听话"的 token——靠 `R_followdiv` 直接奖励对齐**：
- 训练时对每个 prompt **随机 sample** `d ∈ {0.1,0.3,0.5,0.7,0.9}`，写进 `<div:d>`。
- 加 reward 项 `R_followdiv = 1 − |ILD(retrieved) − d|`：检索结果的 intra-list diversity 越接近请求值 `d`，奖励越高。
- policy 因此学会"`d` 高→生成更宽/更跨类目的 query→检索更发散"，"`d` 低→更聚焦"。
- 推理时调用方把 `<div>` clamp 成想要的值，**一个 policy 扫出整条 frontier，无需为每个点重训**（对比 baseline：每个 d 重训一个固定模型）。
- 参考 CoRec 的 token-controlled inference 范式（§ 文献 5）；frontier 评估用 CCBQP 的 ILD-vs-Recall 可视化（§ 文献 6）。

**为什么 H3 需要 token 而 H2 不需要**：diversity 目标值是**外部指令**——prompt 里没有任何字段能让 policy 推出"调用方现在想要多发散"，所以必须显式喂一个 `<div>` 输入。而 H2 的"信 profile 还是 session"**完全可以从已有的 PROFILE/SESSION 字段推断**，无需额外 token。这就是两者的本质区别，也是为什么 H3 留、`<rely>` 删。

### C.3 验证手段

| 假设 | 验证手段 | 成功判据 |
|---|---|---|
| **H2** | 分桶 recall（全体 / 延续 / session-shift / cold-start）+ **−session ablation**（去掉 `[SESSION]` 字段重训/重测） | shift & cold-start 桶上 Ours 显著高于 flat；**−session ablation 在这两桶掉得最狠**（§B3-d）。聚合指标看不出 H2，必须分桶 |
| **H3** | 扫 `<div>` 0.1→0.9，画 (Recall, ILD) Pareto；看 follow error `|ILD−d|` 随训练下降 | frontier 有可观张开（ILD range > 0.05）+ ILD 单调跟随 `d` |

> **H2 证据的核心是 `−session` ablation 的「差值」**：不是"聚合涨了"，而是"去掉 session 后，恰恰在 shift/cold-start 桶掉得最狠"——这定位出 session 信号的因果贡献落在该落的场景上。这比一个 latent token 的 clamp 实验更简单、更稳、也足够有说服力。

### C.4 实现要点与坑

- **H2 的最大风险是 session 信号太弱**：MIND 一次 impression 平均仅 ~1.5 次点击，单次点击难代表"session intent"；且 ~33% 用户只有 1 条 impression、无历史 session。→ **session 的数据来源是个待定的设计点**（候选：用 impression 内多点击的共性 / 把 history 尾部切作 session〔LLM-TUP 范式〕/ 合成反事实样本）。这关系到 H2 在 MIND 上的可行性，需单独定。
- **shift / cold-start 样本要 oversample**：否则 policy 见不到该降权的情形（见 C.1 前提）。
- **`<div>` 格式**：用固定词表 token（或保留特殊 token），加 `R_format` 惩罚非法输出。
- **与 H1 的关系**：H2 不新增任何 token、不新增 reward 分量（靠主 recall 塑造，只需 prompt 带 SESSION + 数据里有矛盾样本）；H3 新增一个输入 token `<div>` + 一个 reward 分量 `R_followdiv`。两者都不动 H1 的 recall 主干。

---

## §D RecSys 生成式检索谱系与定位（最重要）

> 这一节确定本项目的对标谱系，并据此定位 contribution、数据集、评估。

### D.1 对标定位：本项目属于 RecSys，不是 IR

**PBR / DMQR / LeReT 是 IR / RAG 的 query 改写，不是本项目的对标**：它们的用户**给一个 query**，模型改写它去找"能回答问题的文档"，ground truth 是相关性/答案正确性。

我们是 **RecSys**：用户**没有 query**，模型从用户历史/状态**生成** query 去推荐 item，ground truth 是**用户行为**（click/购买）。GLoSS 一句话点破区别：IR 方法"聚焦经典信息检索任务，用户提供显式 query；相比之下我们聚焦推荐任务，不需要用户提供任何显式输入"。

→ **正确的对标谱系（我们的家谱）：**

```
GPT4Rec (Amazon, 2023)  历史 item titles → beam search 生成多条 query → BM25 检索 → 推荐
                         首个"生成 query 再检索"的推荐框架；multi-query 提升 diversity
   ↓
GLoSS (2025)            历史 → LoRA-LLaMA3 生成 query → dense 语义检索（替代 BM25）→ 推荐
   ↓
Rec-R1 (2025)          历史/query → LLM 生成文本 → 冻结 retriever → 检索 metric(NDCG) 当 reward
                         → GRPO 闭环优化；首个 RL 闭环；证明 SFT 上限=GPT-4o，RL 才能突破
   ↓
我们                    + 任务从单目标重定义为多意图(C1) + 意图冲突动态信任(C2) + 可控多样性(C3)
```

PBR/DMQR/LeReT 降级为"相关的 IR 工作"，**不是头号对标**。

### D.2 头号对标 = Rec-R1（必须当 baseline，想清楚差异）

Rec-R1（2025.3，开源，Qwen-2.5-3B-Instruct base）与我们重叠最深 —— 它已经做了：RL+GRPO+检索 metric reward+从历史生成 query+冻结 retriever+cold-start(inductive) 验证。**"用 RL 生成 query 做推荐"是它的，不是我们的。**

它**没做**、即我们的真空白：
- **单 query / 单意图**（无多意图源概念）→ 我们的 C1
- **无 session 动态降权**（它的 sequential rec 就是"历史→下一item"）→ 我们的 C2
- **无可控 diversity**（无 `<div>`，不扫 Pareto）→ 我们的 C3
- **无"超出历史"的意图**（target 永远是真实下一 item，没有 Exploratory/Zeitgeist）

**Rec-R1 给的免费弹药**：
1. 它的 **Fact 1（SFT 性能上限 = 数据生成 policy 如 GPT-4o）** → 直接帮我们论证"为什么要 RL 而非只 SFT"。
2. 它**不做 SFT，直接从 Instruct 上 GRPO**，且证明这样**保留通用能力**（SFT 在 IFEval 掉 27 分，RL 不降反升）→ 我们可考虑同样跳过 SFT，省掉伪标签那摊事（前提：验证 zero-shot 起点 reward 非 0）。
3. 它的 reward **极简（只用 1 个 NDCG，无 reward model，无辅助分量）** → 提醒我们：方案 A 设计的 5 个 reward 分量要么做 ablation 证明必要，要么砍掉简化（审稿人会问"Rec-R1 一个就够，你为什么要 5 个"）。
4. 它自承"仅靠历史预测下一 item 在语言空间里很难（过去与未来 item 关系弱/非因果）" → 这是 C2(H2) 的现成切入点。

### D.3 RecSys 生成式检索线的数据集（领域共识）

| Paper | 数据集 | 评估协议 | 库规模 | 一句话 pipeline |
|---|---|---|---|---|
| GPT4Rec (2023) | Amazon **Beauty / Electronics** | leave-one-out, Recall@K | 1.2万 / 6.2万 item | 历史→beam search 多 query→BM25→推荐 |
| GLoSS (2025) | Amazon **Beauty / Toys / Sports** | leave-last-out, **full-catalog**, R@5/N@5 | ~1–4万 item | 历史→LoRA-LLaMA3 生成 query→dense 检索 |
| Rec-R1 (2025) | **ESCI / Amazon-C4**(search) + Amazon **Beauty**(seq) | leave-one-out, NDCG/Recall | Beauty **43,982 item** | 历史/query→LLM 生成→检索→metric 当 reward→GRPO |
| TIGER (2023) | Amazon **Beauty / Sports / Toys** | leave-one-out, R@K/N@K | ~1–4万 | item→semantic ID；seq2seq 生成下一 item 的 ID |
| Act-With-Think (2025) | Amazon **Beauty / Sports / Toys** | leave-one-out, R@K/N@K | ~1–4万 | chunk 自回归生成 item |

**领域共识极清晰**：**Amazon Beauty/Toys/Sports + leave-one-out + Recall@5/NDCG@5 + full-catalog 检索**。审稿人最认这套。但**全是 sequential（单目标），没人做多意图**——这正是我们的空白，也意味着这些数据集**没有源标注，源要自己构造**。

### D.4 数据集定位：MIND 主 + Amazon 副

> 数据集分工同时考虑"对齐领域 baseline"和"各源信号强弱"两个维度。

**关键权衡**（两个数据集各有死穴）：

| | Amazon Beauty/Toys/Sports | MIND |
|---|---|---|
| 对齐领域 / 现成 baseline | ✅ 强（GPT4Rec/GLoSS/Rec-R1 都在） | ⚠️ 弱（不是这条线标准） |
| 能构造的源 | **3 个（P/E/T 都可用、**无 Z**）** ✅（实测确认） | **4 个全有** |
| 源区分度 | ⚠️ 低（P/T 重叠，热销品=大众口味） | ✅ 高（事件/热点能分开） |
| 多意图核心 claim 能否验证 | ⚠️ 勉强（源太少太重叠） | ✅ 充分 |
| 评估难度 | ✅ 易（leave-one-out 成熟） | ⚠️ 全库 retrieve 有 exposure bias |

**结论分工**：
- **MIND 主战场**：源强、区分度高 → 验证多意图核心（C1）+ C2 + C3。Zeitgeist 是 Amazon 给不了的亮点。解决评估难题用候选内 rerank / 受控候选池，**不做全库 retrieve**（避开 exposure bias，你 Week1-2 测到的 0.02 就是全库 retrieve 的结果）。
- **Amazon 副战场**：源弱但是领域标准 → 对齐 + 蹭 baseline（直接和 GPT4Rec/GLoSS/Rec-R1 比）+ 证明"换领域换源依然成立"（普适性）。
- **KuaiRand 可选**：random-exposure 子集做 Exploratory 的无偏验证。

### D.5 源构造：通用接口 + 两领域实例化

**"源"不是数据集自带标签，是从行为日志按规则构造的。** 通用接口 = 把"某次行为的 target item"映射到"是否属于该源"：

| 源 | 规则 | MIND（新闻，主） | Amazon（电商，副） |
|---|---|---|---|
| Personalized | target 落在历史偏好内 | 历史 category/entity 命中 ✅ | 历史 category/brand 命中 ✅ |
| Exploratory | target 在历史之外（novel；可用连续 novelty 放宽） | novel category click ✅ | novel category 购买 ✅ |
| Trending | target 在行为时刻全局窗口高热度 | 前 1h 全局 click top-5% ✅ 强 | 前 7 天购买 ≥95 分位 ✅ 中等可用（实测与 P 仅 13% 重叠，独立信号） |
| Zeitgeist | target 关联实体当时 burst | 实体 burst（事件）✅ | ❌ 无对应物 |

**诚实声明**：Amazon 上 3 个源都可用（实测，P 11.7万 / E 58.3万 / T 11.2万，T 与 P 仅 13% 重叠）。核心 claim 放 MIND（4 源全、含 Zeitgeist、区分度更高），Amazon 作"换领域换源仍成立"的普适性证据。Exploratory 两域都受曝光偏差，无偏验证留 KuaiRand。详见 §F。

### D.5b MIND 上 4 源的精确标定算法（从原始数据出发）

> 这一节把 §D.5 的通用规则在 MIND 上**落成确定性代码**（`src/build_targets.py` + `src/stats_utils.py`），
> 含精确阈值、N/A 处理、以及"一条点击可多源/可零源"的语义。所有阈值在 `config.yaml: targets`。

**原始数据：**
- `behaviors.tsv`：每行一次 **impression** = 用户在时刻 `t` 看到的一屏。字段 `user_id` / `time` /
  `history`（该用户过去点过的 news 列表）/ `impressions`（这一屏的候选，每个带点击标签
  `N123-1`=点了、`N456-0`=没点）。
- `news.tsv`：每条 news 的 `category`（~17 个一级类目）/ `subcategory` / `title` / `abstract` /
  **`entity_ids`**（标题正文挂的 Wikipedia 实体）。
- 预处理另算 **`first_seen`**：每条 news 在日志中**首次出现**的时间（判断"是不是刚出的"）。

**起点：源标注只针对被点击的 news**（`build_targets.py:166`：`clicked = [nid for nid,lab in items if lab==1]`）。
对**每条 clicked news** 独立判断它属不属于各源——**可同属多个，也可一个都不属于**。

| 源 | 判定规则（对每条 clicked news） | 信号维度 | N/A 条件 | 阈值（config） |
|---|---|---|---|---|
| **Personalized** | category ∈ 用户 history 的 **top-3** 类目 | per-user 历史 | history 空（冷启动） | `personalized_top_k_cat: 3` |
| **Exploratory** | category ∉ 用户 history 的 **top-5** 类目 | per-user 历史 | history 空 | `exploratory_top_k_cat: 5` |
| **Trending** | ∈ 时刻 t 的 **[t−1h, t]** 全局点击 **top-5%** 热门池 | per-time 全局 | 该窗口无点击（罕见） | `trending_window_hours: 1` / `trending_quantile: 0.95` |
| **Zeitgeist** | **24h 内新出**（`first_seen` 距 t<24h）**且** 挂的某实体**今日 burst** | per-time 全局事件 | 数据第 1 天（无 baseline） | `zeitgeist_news_age_hours: 24` |

**逐源细节：**
- **Personalized / Exploratory（一对，靠同一份历史类目分布切）**：统计 `history` 里每条 news 的 category，
  取最常见的前 k 个。命中 top-3 → Personalized；落在 top-5 之外 → Exploratory。**第 4/5 常看类目两源都不算**，
  是故意留的缓冲带，避免把"还算熟悉"误判成探索。history 空 → 两源都标 **N/A（不是 0 reward）**。
- **Trending（看全局，不看个人历史）**：先把所有用户点击拉成 `(time, news_id)` 事件流，
  `compute_trending_pools` 用双指针滑窗对每个时刻算 `[t−1h,t]` 内各 news 的点击数，取 **≥95 分位**组成热门池。
  这次点的 news 在**那个时刻**的池里 → Trending。注意它是个 `∩`：**全局在热 ∧ 这个用户点了**。
- **Zeitgeist（最严，两个条件同时）**：(a) news 是 24h 内刚出的；(b) 它挂的某个 Wikipedia 实体今天 burst。
  burst 判据（`is_entity_burst`）：`today_freq >= max(3.0 × mean(前3天该实体日频次), 2)`——今天挂该实体的**新出**
  news 数是前 3 天日均的 **≥3 倍**，且 `min_today=2` 防"全新实体只出现 1 次也算暴涨"。第 1 天无 baseline → N/A。

**一条点击可多源 / 可零源**：例如一条刚爆的体育大事件被体育迷点了，可能同时是 Personalized（体育在他 top-3）
+ Trending（全局在热）+ Zeitgeist（实体 burst）；而一条普通的、不热的、熟悉类目的旧新闻可能四源都不沾、不进任何 target。

**两个维度小结**：Personalized/Exploratory 是 **per-user**（只看本人历史）；Trending/Zeitgeist 是 **per-time**
（全用户共享的当时段统计，可预计算缓存——与 §A.1 的 TRENDING/ZEITGEIST CONTEXT **同源同一套统计**）。

> 补充：以上是**单屏**源标注；真正的训练 target 还要把它**向后滚 next-5**（跨多屏，`build_future_targets`），
> 每条未来点击带着它**在自己那屏**算出的源标签。这呼应 §0.4 / §C 的多意图叙事——并存意图往往分散在后面几屏。

### D.6 评估对齐 RecSys 标准

- **主指标**：Recall@K / NDCG@K（K=5,10），**分源报告 + 聚合报告**（对齐 PBR 的 per-category、GPT4Rec/GLoSS 的 Recall@5）。
- **协议**：leave-one-out（held-out 下一行为当 target）。
- **MIND 上避开全库 retrieve**：用候选内 rerank（Week1-2 的 ~37 候选）或受控候选池（真实候选 + 采样负样本），防 exposure bias 把"好但没曝光"算 miss。
- **LLM-as-Judge**：⚠️ **只当辅助指标**（query 意图区分度 / novelty / 是否 keyword stuffing），**绝不当主指标** —— query 是内部召回表示，不要求用户可读；judge 评不了"检索到没"，且 reward 与评估同 judge 会循环论证。
- **H2 证据核心**：分桶（延续/shift/cold-start）+ **−session ablation**（去掉 SESSION 在 shift/cold-start 桶掉得最狠）。
- **诚实成功标准**：不要求 Exploratory/Zeitgeist 绝对值追上 Personalized；成功 = 相对各源自己 baseline 的提升 + 更高 novelty。

### D.7 Baseline 设计与"和 Rec-R1 公平对比"的完整论证

> 这一节记录 baseline 怎么设计才公平。结论来自读 Rec-R1 原文。proposal 只放简写，完整推理在这。

**两个 baseline：**
- **B1 单表示检索**：把 profile/history 编码成**一个向量**直接 retrieve top-K。这是"单一扁平表示"的现状做法，对照 H1 的"多意图 vs 单表示"。
- **B2 Rec-R1（单目标）**：头号对标。生成"预测下一个真实 item"导向的 query，retrieve top-K。

**Rec-R1 的真实形态（读原文 case study 确认）**：它生成的是**一条信息极其丰富的 query**，不是多条。ESCI 例子里它把 "play station 3" 改写成一条含存储/Blu-ray/used-vs-new/配置的长 query，NDCG@100 从 0 → 78.53。**它靠"把一条写细"提升检索，没有原生的"生成多条 query"机制。**

**两个不公平的对比方式（要避免）：**
- ❌ **喂 Rec-R1 我们的 prompt 接口（含 `[SOURCE]` 字段）让它按源生成 4 条**：不公平。Rec-R1 的 reward 把输出焊死在"下一个真实 item"，它训练时没见过 SOURCE 字段，不认；强行喂它，4 条会往"延续口味"塌——审稿人会说"你给它没训练过的输入格式，当然不行"。
- ❌ **强行让 Rec-R1 用 beam search / 多次采样出 N 条**：beam search 是 GPT4Rec 的机制，不是 Rec-R1 的，也不是我们的；塞进来等于改了对比双方的设计。Rec-R1 原生就是"一条写细"，逼它出 N 条是改造它。

**正确的公平对比（不动任何一方设计）：**
- 两边各用**自己最自然的形态**：Rec-R1 = 一条详细 query；我们 = 按源 N 条 query 合并。
- **关键公平控制 = 最终 top-K 预算相同**：不是"我们 4 条 each top-20 = 80 个 vs 它 1 条 top-20"，而是**所有方法最终都截到同样 top-K** 再比 recall。这样"结果数量"这个变量被控住，剩下唯一区别就是"单目标一条 vs 多意图多条"的覆盖能力。
- **比两个量**：
  - **aggregate Recall@K**：把所有源 target 合起来当 ground truth，看谁在同样 top-K 里覆盖了用户更多真实 click。证明"即使一条 query 写得再细，单目标也覆盖不了并存多意图"。
  - **per-source Recall@K**：B2 单目标 query 在 **Exploratory/Zeitgeist 上几乎必然≈0**（它只指向"最可能的下一个 item"，不探索）；我们在这些源上有命中 → **分源对比直接可视化"单目标抹掉了哪些意图"**，比 aggregate 更有说服力。

**recall 怎么算（澄清 ground-truth 多个的情况）：**
- Rec-R1 的 seq rec 是 leave-one-out，**ground truth 只有 1 个**（下一个真实 item）→ Recall@K 退化成 Hit@K（中没中，单用户 0/1），报出来是全体平均（如 3.53% = 3.53% 用户命中）。
- 我们的 ground truth **每源/每次可能多个**（用户一次点了多条、还按源拆）→ Recall@K = |topK ∩ 该源target| / |该源target|，是真正的"覆盖比例"（如命中 2/3）。**这反而是表达优势**：多个 ground truth 让"多意图覆盖了更多用户需求"可被量化。

**LLM-as-Judge（辅助，重申）**：只佐证 recall 测不到的——意图区分度 / 可读性 / Exploratory 真实探索性；绝不当主指标、绝不与 reward 同 judge。

---

## §E LLM 生成 query/profile 做推荐 —— 四路线全景（Prompting / SFT / RL / Multi-interest）

> "用 LLM 生成 query/profile 做推荐"是个活跃领域，按**训练方式**分四条路线（Prompting / SFT / RL / Multi-interest）。以下每篇都 fetch 原文核实过 pipeline，非凭搜索片段。**关键结论：四条路线、所有工作，全是"单 profile / 单 query → 单目标"，没有一个做多意图并行——这就是我们的空白。**

### E.1 路线一：Prompting / Zero-shot（不训练，纯 prompt）
模型参数不更新，靠 prompt engineering 让 LLM 生成 profile/query。
- **LLM-REC**（Lyu 2023）：用四种 prompting 策略增强 item 描述，拼进输入喂给下游推荐模块。解决"item 描述信息不全"。pipeline：prompt LLM 扩写 item 描述 → 拼接 → 下游推荐。
- **ONCE**（Liu 2024）：prompt LLM 总结用户浏览历史的主题/兴趣区域成 profile，帮下游捕捉偏好。pipeline：prompt 闭源 LLM 出 profile + 开源 LLM 微调，组合。
- **HyDE / Query2Doc**（IR 起源）：prompt LLM 生成假设性文档/段落当 query 去检索。解决"query 太短/信息少"。
- **共同局限**：policy 固定、不更新 → profile/query 质量不稳、**不与下游任务对齐**（Rec-R1/LangPTune/LettinGo 都批判这点）。

### E.2 路线二：SFT / 监督微调（用标注微调）
- **GenUP**（arXiv:2410.20643）：先 prompt 生成 200 词 NL profile（含 Big-Five 人格预测），再用它当 system prompt 做 **SFT**，用于 next-POI 推荐。解决"长历史轨迹太长 + 冷启动"。pipeline：生成 NL profile → SFT → POI 推荐。
- **Richardson 2023**：微调 LLM 生成 task-aware 的用户历史摘要。
- **共同局限**：SFT 把生成**焊死在固定格式/标注**上。两个问题：(a)"ground-truth profile"难定义（最优 profile 取决于下游表现，不是预先标好的）；(b) 固定格式限制多样性。**LettinGo 和 Rec-R1 都明确批判这点** → 催生路线三。

### E.3 路线三：RL / 偏好对齐（用下游任务反馈优化）← 我们在这条
不依赖标注，用**下游推荐表现**当反馈优化生成器，突破 SFT 上限。
- **GPT4Rec**（2023）：历史 item 标题 → GPT-2 beam search 生成多条假设性 query → BM25 检索 → 推荐。开创"生成 query 再检索"。
- **GLoSS**（2025）：同范式，检索器升级为 dense 语义检索，生成器 LoRA-LLaMA3。
- **Rec-R1**（2025，头号对标）：GRPO + 检索 metric（NDCG/Recall）当 reward，闭环优化，无 reward model、不做 SFT。证明 SFT 上限=GPT-4o、RL 保通用能力。生成**一条信息丰富的 query**。
- **LangPTune**（arXiv:2410.18870，Cornell）：**首个端到端训练** LLM 生成 NL profile 的框架。encoder(LLM) 生成 profile → decoder(排序模型 Mxbai) 按 profile 排序 item。提出 **RLSO**（一种 RL/DPO 式算法）：对每个用户采样多个 profile，用下游排序质量 U(MRR/NDCG) 当 reward 优化 encoder，KL 锚定保可读性；同时对比学习联合训 decoder。解决"zero-shot profile 质量不够"。数据 Amazon-Movie-TV。pipeline：history → 生成 profile → 排序模型按 profile 检索 → 排序质量当 reward → RLSO 更新。
- **LettinGo**（KDD 2025，arXiv:2506.18309，Microsoft）：三阶段生成**多样**的 NL profile。① Profile Exploration（多个开/闭源 LLM 生成多样 profile）→ ② Task-Driven Evaluation（profile 喂下游、按推荐表现打分）→ ③ Profile Preference Alignment（用表现好坏构造 pairwise 偏好，**DPO** 对齐生成器）。明确批判 SFT 的"刚性格式"。解决"固定格式 profile 抓不全用户行为多样性"。数据 MovieLens-10M / Yelp / Amazon-Books。
- **RecLM**（arXiv:2412.19302）：RLHF 精炼 profile 生成，处理 prompt-training 不一致 + 个性化-协同权衡。

### E.3b 路线四：Multi-interest（学到的向量，不是生成文本）

> 这条线生成的是 latent 向量而非文本，需与本项目区分清楚，尤其 GPR4DUR。两篇都 fetch 原文核实过。

- **kNN-Embed**（arXiv:2205.06205，2022，Twitter）：把用户的**单个 dense embedding 拆成多个 embedding 的混合**——先把 item 全局聚类，按用户与各 cluster 的交互聚合出"混合表示"，再对稀疏用户做最近邻平滑。定位是 ANN 召回阶段的 candidate generator，目标是提高 recall + 多样性。数据 Twitter-Follow / DBLP / ArXiv 引用预测。
- **GPR4DUR**（arXiv:2310.20091，NeurIPS 2024，Google）：把用户表示成 item-embedding 空间上的一张**密度图**（density-based user representation），用**高斯过程回归（GPR）**拟合：用户历史 item 周围密度高、没去过的地方密度低；**GP 的后验方差给出"不确定性"**，再用 **bandit（UCB / Thompson sampling）** 对不确定区域做 exploration。好处：不用手动定兴趣数 K、带不确定性、比点表示省维度。明确自称是召回阶段的 candidate generator，且"其他目标的 generator 可与之并行"。数据 Amazon / MovieLens / Taobao，category 当 interest。

**这条线相对我们的 gap（区分点，present 要讲清）：**
1. **表示是 latent 向量/密度，不可解释** —— 不具可解释性，我们是可读 NL query。
2. **困在用户已知历史** —— interest 定义就是历史 item 的 category（`C(Vu)`），长不出陌生领域（我们的 Exploratory）或当下事件（Zeitgeist）。
3. **⚠️ "exploration" 同词不同义** —— GPR4DUR 的 exploration = 用不确定性在**已知兴趣**里对没把握的区域试探（exploration-exploitation 那个 exploration）；我们的 exploration = **跨出历史进入陌生领域**。不点破，审稿人会以为 GPR4DUR 已经做了我们的探索。
4. **接不进外部时变信息** —— 输入只有历史 item embedding，没有 `[CONTEXT]` 口子，用不了"本周热点/新闻"。
5. **无"冲突时信谁"机制** —— 一视同仁拟合历史所有兴趣，没有 H2 的"长期画像 vs 当前会话冲突时降权"。
- **它自己给我们留了门**：明说 candidate generator 可并行 → 我们可定位为"一个可解释、能跨历史探索的文本生成式 generator，与 GPR4DUR 这类 embedding 密度方法互补"。

### E.4 四条线的共同盲区 = 我们的空白

| 路线 | 代表 | 生成什么 | 服务什么目标 | 多意图？ |
|---|---|---|---|---|
| Prompting | LLM-REC, ONCE, HyDE | 1 个 profile / 1 条 query | 单目标 | ❌ |
| SFT | GenUP, Richardson | 1 个 profile | 单目标 | ❌ |
| RL/对齐 | Rec-R1, LettinGo, LangPTune, GPT4Rec, GLoSS | 1 个 profile / 1 条 query | 单目标(下一个真实 item) | ❌ |
| Multi-interest | kNN-Embed, GPR4DUR | 多个**向量/密度**（latent） | 覆盖已知兴趣 | ⚠️ 多向量但不可解释、困在历史 |

- **所有路线都生成"单一" profile/query 或 latent 向量，服务"单一/已知"目标**。
- 即便 GPT4Rec 用 beam search 出多条、LettinGo 探索"多样" profile、GPR4DUR 用不确定性探索，**那都是在拟合同一个单目标或已知兴趣**，不是"为并存的不同意图分别、可解释地服务"。
- **没有一个把推荐建模成多意图并行、可解释的 NL query 生成。这是我们 C1 的空白，且现在是"在一个充分研究的领域里的真空白"。**

### E.5 两个对我们有用的"免费弹药"
- **LettinGo / Rec-R1 都批判 SFT 焊死格式** → 支持我们"为什么要 RL 而非只 SFT"（和 Rec-R1 Fact 1 互补）。但注意：我们的方案**仍用 SFT warm start**（见 Training Plan），定位是"SFT 起步、RL 突破"，不是纯 RL —— 论述时要说清"SFT 作热启不作终点"，避免和这个批判自相矛盾。
- **LangPTune 的 RLSO / LettinGo 的 DPO** 是 GRPO 之外的可选对齐算法。我们选 GRPO（4 源天然 group），但可在 report 注明 DPO/RLSO 是 fallback。

---

## §F Amazon Beauty 副战场 — 实测可行性结果

> 数据：Amazon Reviews 2023, Beauty and Personal Care, **5-core benchmark**。leave-one-out（最后一次购买为 target）。**这是真实跑出的结果，不是估计**，为 §D.4/§D.5 的数据集分工提供实测依据。

### F.1 Setting 完全符合
| 维度 | 值 |
|---|---|
| user / item / 交互 | 729,576 / 207,649（meta 100% 覆盖）/ 662 万 |
| timestamp | 13 位毫秒级，跨度 2000–2023（2014+ 密集）|
| 序列长度 | mean 9.08 / median 7，**100% 用户 ≥3**（leave-one-out 充足）|
| category | 4–5 级，最细 545 类，0% 空；每用户覆盖 mean 7.37 类，99.8% ≥2 类 |

### F.2 三源数量（关键：3 个源，不是 2.5 个）
| 源 | target 实例 | 覆盖率 | 与 P 重叠 |
|---|---|---|---|
| Personalized | 117,083 | 16.0% | — |
| Exploratory | 583,152 | 79.9% | 0%（互斥）|
| **Trending（7天，采用）** | 112,411 | 15.4% | **13.2%** |

- 三源全部 20–100× 超过 5K 安全线，量级与 MIND 同级。
- ⚠️ **分布与 MIND 相反**：Exploratory(80%) ≫ Personalized(16%)。因电商"最后一次购买"多是历史没买过的细类目（novelty 中位数=1.0）。对 E 是好消息，P 偏少但 11.7 万仍足够。

### F.3 ★Trending 可行（GO）★ — 电商 Trending 是独立信号
两个潜在失败都没发生：
1. **数量够**：7天窗 11.2 万、30天窗 18.6 万。
2. **与 P 可区分（最关键）**：三种窗口与 P 重叠都仅 **~13%** → **~87% 的 Trending target 不在用户历史品类**。**电商 Trending 是独立于 Personalized 的信号，不是"热销=大众口味"的退化。**
- **采用 7 天窗**：语义贴"当下突然火"（30天偏"近期持续流行"，把慢热也算进来）；代价是数量略少但远超所需，且与 P 重叠最低（13.2%）。
- face validity：抽查 trending item（La Roche-Posay 洁面、Beetles 美甲套装 cnt=140 等）均为购买时刻真实热销品。
- 窗口密度：73.7% target 在前 30 天有同品购买、47.8% 在前 7 天 → 95 分位阈值有效，非稀疏噪声。

### F.4 Profile/Session 切分 + H2 的诚实边界
- **PROFILE** = 全历史去掉 session（互斥），mean 6.9 / median 5，≥3 个占 91.1%。
- **SESSION** = 最后 ≤3 次 ∩ 最近 30 天（可空），**38.6% 用户非空**。
- **H2 不在 Amazon 验**，三重限制：(1) interactions 是"写过评论的购买"（幸存者偏差 + 79% ≥4 星正偏）；(2) Amazon 无浏览流、历史短(median 7)；(3) session 受评论偏差。→ **H2 主证据留 MIND**；Amazon 的 session 空/非空作天然 cold-start 对照。
- 有意思的旁证：session 非空用户中 **90.5% 的 session 引入了 profile 没有的新品类** → Amazon 上的（有偏）H2 shift 样本，可作补充不作主证。

### F.5 对项目的净影响
- **Amazon 能干净实例化 3 个源**（P/E/T）→ 这是 §D.4/§D.5 数据集分工的实测依据。
- **核心多意图 claim 仍放 MIND**（4 源全、含 Zeitgeist、区分度更高），Amazon 作普适性证据 —— 分工不变。
- **proposal 在 Amazon 上声明"3 个源"**，Problem Statement 用 Amazon 跨领域印证（Trending 与 P 仅 13% 重叠）。
- 产出 train-ready 宽表 `amazon_dataset.parquet`（729,576 行，含 profile/session/三源标签/novelty）。


- **最佳数据集组合**：以 **MIND (Microsoft News, ~1M users / ~160K news / >15M impression logs)** 为主战场验证 H1/H2/H3（天然有 trending 流、zeitgeist 时间戳、impression session、cold-start news），辅以 **KuaiRand-1K**（1,000 users / 4.37M items / 11.7M std + 43,028 random-exposure interactions over 7,388 items）验证 exploratory 源（随机曝光视频提供无偏 exploration target），用 **Amazon Reviews 2023 (Movies_and_TV 子集，8.5M users / 757.8K items / 17.3M ratings)** 作为与 Prime Video 同生态的 robustness 验证。
- **最佳训练栈**：Qwen2.5-1.5B-Instruct + 冻结 BM25/BGE/hybrid retriever（MIND 文档用 metadata-enriched text），warm-start 用 GPT-4o/Sonnet 生成的 SFT 伪标签（4 个源各一条 sub-query），然后 GRPO（含 KL-to-SFT 约束）做 RL；retrieval Recall@K 为主 reward，源对齐分数 + 1-ILD 为辅助 reward；diversity-control vector 作为 prompt 中的 conditioning token（H3）。
- **最具借鉴价值的先验工作**：**LeReT**（ICLR 2025，RL 探索 search query 的范式，IPO/DPO + 多样化 few-shot 采样，"can improve the absolute retrieval accuracy by up to 29%"）、**DMQR-RAG**（多 query rewriting 的 diversity 形式化，4 种 rewriting strategy）、**Nogueira & Cho 2017**（task-oriented query reformulation 开山之作，reward=document recall，与本项目 H1 完全同构）。

---

## Key Findings

1. **没有现成的端到端 RL 多源 personalized query generator**。现有最近工作 PBR (arXiv:2510.08935) 仍是 supervised/zero-shot；LeReT 是 RL 但只生成 single query；DMQR-RAG 生成 multiple query 但用 prompt + adaptive selection，不是 RL。**本 intern project 处于 LeReT × DMQR-RAG × Personalized-RAG 的交叉空白点**。

2. **H1（RL 多源 query 生成）有充分的方法基底**：Nogueira & Cho 2017 给了 reward=recall 的范式；LeReT 给了 preference-based RL（IPO）+ diverse few-shot 探索；PrLM 给了 GRPO + contrastive reward model 用于 personalized RAG。三者拼起来即是 H1 的实现配方。

3. **H2（session-state conditioning）的支持最薄**：直接对应工作只有 "Effectiveness of LLMs in Temporal User Profiling" (arXiv:2511.00176)，且它本身只做 short/long-term profile 的 attention 融合，不是 RL，也不解决 profile-context mismatch 的动态降权。这是本 project 最大的差异化 contribution 点。MIND 天然分离 history（长期）和当前 impression session（短期），最适合验证 H2。

4. **H3（diversity-control vector）的形式化已有**：CCBQP (arXiv:2604.02554) 给出显式的 relevance-diversity Pareto 形式化；CoRec (arXiv:2511.17913) 给了 token-controlled inference 的范式。把 diversity scalar 作为 prompt 中的 control token 是最直接的实现路径。

5. **数据集结论**：MIND 是唯一同时满足"丰富文本 metadata + impression session + 显式 timestamp + 高频 cold-start item + 公开 leaderboard"五条件的公开数据集，是首选基准。Amazon Reviews 2023 Movies_and_TV 子集能模拟 Prime Video 场景但缺 impression session。KuaiRand-1K 中的 43,028 条随机曝光交互是 exploratory 源的天然 ground truth。

---

## 文献逐篇分析（16 篇）

### 1. Personalize Before Retrieve (PBR) — arXiv:2510.08935 (AAAI 2026)
- **做什么**：RAG 检索前对 query 做 personalized expansion，针对两个 challenge：用户表达风格多样、用户语料语义结构异质。
- **Pipeline**：P-PRF（Personalized Pseudo Relevance Feedback）从历史提取语言模式生成 pseudo-utterance；P-Anchor 对用户语料构 semantic graph，用 PageRank 找中心 topic 来 anchor expansion。
- **训练数据**：PersonaBench（合成 private user data benchmark）；非训练，zero-shot/few-shot 为主。
- **关键技术**：PageRank on user-corpus semantic graph；prompt-driven expansion；无 RL。
- **与本项目关系**：**最接近的 prior**，但属 supervised/zero-shot，**完全没有 RL**，也没有多源设计。我们的 H1 正好补这个 gap。可作重要 baseline。

### 2. ProEx — arXiv:2512.00679 (2026)
- **做什么**：单 profile 不足以表达复杂意图；用 CoT 生成 multi-faceted profile，每个反映一个 facet，通过 "environment" 概念做不变性约束。
- **Pipeline**：LLM 生成原始 profile → CoT 迭代生成 K 个低相似度额外 profile → 投影 embedding → environment = profile 线性组合 → 最小化 environment 间差异提取不变特征 → contrastive regularization。可插 SASRec/LightGCN。
- **训练数据**：Amazon datasets（5-core 子集）+ Yelp。
- **关键技术**：Environment Invariant Learning + contrastive loss + cross-space alignment。
- **与本项目关系**：**强支撑 H1**——证明 multi-profile 优于 single profile，正是我们 4 源设计的核心动机。可在 H1 baseline 加 "ProEx-style multi-profile, fixed routing" 消融。

### 3. Pep: Cold-Start via Training-Free Priors — arXiv:2602.15012 (2026)
- **做什么**：把 cold-start 表述为 **routing problem**——"each task admits dozens of preference dimensions, yet individual users care about only a few"。用 question budget 通过结构化先验做 Bayesian inference。
- **Pipeline**：Offline 从完整 profile 学 structured world model（dimension correlation prior）；Online 用 training-free Bayesian inference 选 informative question，预测完整 profile。
- **关键技术**：把 RL 在 multi-turn 上的失效作为 motivation——"learned policies collapse to static question sequences that ignore user responses"。**用 Bayesian inference 替代 RL**。
- **与本项目关系**：**强支撑 H2 中 sparse-profile 部分**。重要 pitfall——天真 RL 在 sparse profile 上可能退化为静态行为；应在 cold-start 子集显式验证 policy 没有 collapse。其"factored structure"思想：4 个源恰是 factored，每源单独算 reward 能避免 collapse。

### 4. IDProxy: Cold-Start CTR — arXiv:2603.01590 (Xiaohongshu, 2026)
- **做什么**：item cold-start 时 ID embedding 失效；用 multimodal LLM 从 content signal 生成 proxy embedding，与现有 ID embedding space 对齐，端到端优化。
- **Pipeline**：MLLM 编码 item 内容 → proxy embedding → 投影对齐 ID space → 与 ranking model joint train under CTR loss。
- **训练数据**：Xiaohongshu 内部数据（不可复现）。
- **与本项目关系**：**间接相关**——"新 item 用语义 proxy 替代 ID"的模板，对应到我们就是新内容/新用户时 profile 某些 section 应从语义内容替代而非 ID embedding，与 H2 的 down-weighting 互补。

### 5. CoRec: Token-Controlled Reranking — arXiv:2511.17913 (2025)
- **做什么**：LLM reranker 缺 fine-grained 控制；引入 attribute token 作 explicit control signal，避免 hard filtering 的 brittleness。
- **Pipeline**：用户控制指令 → 编码为 token → 与历史一起喂 LLM reranker → attribute-aware ranking。single-token decoding 高效推理。
- **与本项目关系**：**直接支撑 H3**。diversity-control vector 可用相同的 token-conditioning：把 diversity 标量离散化为 control token（`<div:0.1>`…`<div:0.9>`），SFT/RL 随机扫描，inference 由调用方指定。

### 6. CCBQP: Cardinality-Constrained Diversity-Aware Retrieval — arXiv:2604.02554 (2026)
- **做什么**：把 diversity retrieval 形式化为 cardinality-constrained binary quadratic programming，relevance 与 diversity 通过可解释 trade-off 参数 λ 平衡。
- **Pipeline**：目标 `max Σ rᵢxᵢ − λ Σ sᵢⱼxᵢxⱼ` s.t. `Σ xᵢ = k`，non-convex tight relaxation + Frank-Wolfe。
- **与本项目关系**：**H3 的理论形式化**。CCBQP 是 retrieval-time post-hoc，我们 H3 是 generation-time——但其 **Pareto frontier 评估方法学**直接可用：扫描 λ ∈ {0…1}，画 ILD vs Recall@K Pareto curve。

### 7. Counterfactual Inference under Thompson Sampling — arXiv:2504.08773 (RecSys 2025)
- **做什么**：TS 下 action propensity 不易获得，导致 IPS 难用；推导 TS 下各种分布的 propensity 解析表达式。
- **Pipeline**：基于 OpenBandit Pipeline 复现 IPS/DR estimator；为 Beta-Bernoulli、Gaussian 等给出 propensity 表达式。
- **与本项目关系**：**支撑 evaluation**。训练数据是 logged clicks（被线上 policy 偏置），off-policy evaluation 必须 position-debias。可用 IPS/SNIPS 或本文方法估算 propensity。对 exploratory 源尤其重要。

### 8. LeReT: Grounding by Trying — arXiv:2410.23214 (ICLR 2025)
- **做什么**：LLM 多跳 retrieval 生成 query 困难；用 RL + preference-based optimization 让 LLM 试错。"can improve the absolute retrieval accuracy by up to 29% and the downstream generator evaluations by 17%"（基于 Llama-3-8B、Gemma-2-9B，HotpotQA/HoVer）。
- **Pipeline**：DSPy BootstrapFewShotWithRandomSearch 生成 P 个独立优化的 few-shot CoT prompt → 各采样 query 得不同 retrieval → 按 recall 排序构 preference pair → **IPO** 训练 → 可迭代。
- **训练数据**：HotpotQA、HoVer。
- **关键技术**：IPO loss（可换 DPO）；context distillation；**diverse few-shot prompting 作为 exploration 机制**（而非简单高 temperature）。
- **与本项目关系**：**最直接的方法蓝图（H1 的 RL 部分）**。我们"4 源各发一 sub-query"是 LeReT 的多 head 扩展。借鉴：IPO/DPO preference RL、多样化 few-shot 探索、迭代式 on-policy 数据采集。

### 9. Task-Oriented Query Reformulation with RL — Nogueira & Cho, EMNLP 2017 (arXiv:1704.04572)
- **做什么**：RL 训练 NN 重写 query，actions=选 term，reward=document recall。"a relative improvement of 5–20% in terms of recall"。
- **Pipeline**：原始 query → encoder → 候选 term 集选 term（discrete action）→ 重组 query → retriever → recall → REINFORCE。
- **训练数据**：TREC-CAR、Jeopardy、MSA。
- **与本项目关系**：**理论基石**。本项目 reward（retrieval recall per sub-query）完全继承这条范式。区别：他们 term-level discrete action，我们 token-level NL generation。引用必备。

### 10. AMER: Beyond Single Embeddings — arXiv:2511.02770 (NYU, 2025)
- **做什么**：单 query embedding 无法捕获 multimodal 文档分布；autoregressive 生成多个 query vector。"4 and 21% relative gains over single-embedding baselines"。
- **Pipeline**：transformer encoder → autoregressive head 生成 k 个 query vector → 各独立 retrieve → 合并。
- **训练数据**：AmbigQA、QAMPARI。
- **与本项目关系**：**直接同构 H1 的输出结构**——生成 4 sub-query ≈ 生成 4 query vector。**关键借鉴**：AMER 的 autoregressive 生成（每个新 vector condition 在前面已生成的 vector 上）正是"联合生成 4 条 query"方案的理论依据——后生成的 query 能看到已生成的，自然避免重复。可作 H1 强 baseline。

### 11. DMQR-RAG: Diverse Multi-Query Rewriting — arXiv:2411.13154 (Kuaishou, 2024)
- **做什么**：用 4 种不同 information-quantity 的 rewriting 策略生成多样化多 query，再自适应选最少重写。
- **Pipeline**：original query → 4 策略 → 各检索 → Reciprocal Rank Fusion → 自适应选策略。
- **与本项目关系**：**直接同构多源设计**——4 strategy ≈ 4 source。**差异**：他们 prompt-engineered，我们 RL-trained per-source。可作 baseline "DMQR-style fixed templates"。

### 12. LLM-TUP: Temporal User Profiling — arXiv:2511.00176 (ICDM 2025 Workshop)
- **做什么**：LLM 分别生成 short-term / long-term textual profile summary，BERT 编码后 attention 融合。
- **Pipeline**：历史切 recent/historical → LLM 生成两份 NL summary → BERT encode → attention 融合 → content-based recommender。
- **训练数据**：Amazon Reviews Movies & TV + Video Games。
- **关键发现**：sparse 环境下方法本身退化；"greater utility where temporal interests are more clearly separable (e.g., Movies & TV)"。
- **与本项目关系**：**H2 最相关 prior，但非 RL**。H2 就是要解决他们解决不了的 sparse + session-shift。借鉴：short/long-term 二分、Amazon Movies & TV 数据、baseline 对比。

### 13. PrLM: Personalized RAG via Contrastive Reward — arXiv:2508.07342 (CIKM 2025)
- **做什么**：personalized RAG 中 LLM 对 retrieved profile 整合不稳定；显式训练 LLM reasoning。"a reinforcement learning framework that trains LLMs to explicitly reason over retrieved user profiles"。
- **Pipeline**：retrieve profile chunks → prompt LLM 显式生成 reasoning path + response → **contrastively-trained personalization reward model** 评分 → **GRPO** 优化，不需 reasoning path 标注。
- **训练数据**：LaMP benchmark 子集（3 个 personalized text generation 数据集）。
- **关键技术**：GRPO + contrastive reward 替代 explicit annotation。
- **与本项目关系**：**H1 的 RL 算法选型直接借鉴**。GRPO 对本项目合适：一次 rollout 4 sub-query = 天然 group；无 critic 省显存。⚠ PrLM **未给 GRPO vs PPO 消融**，"GRPO > PPO" **不能引 PrLM 作证据**——采用 GRPO 是工程理由（无 critic、原生 group），非 PrLM 的实证比较。

### 14. GPT4Rec — arXiv:2304.03879 (Amazon, 2023) — 头号谱系
- **做什么**：首个"生成 query 再检索"的推荐框架。从用户历史 item titles 用 **beam search 生成多条假设性 search query** → BM25 检索商品 → 推荐。
- **训练数据**：Amazon **Beauty(~1.2万 item) / Electronics(~6.2万 item)**；leave-one-out + Recall@K。
- **关键发现**：生成 K 条 query、每条检索 1 个 item，得到最好的 Recall@K；multi-query 提升 diversity 和 coverage。生成的 query 是**可解释的用户兴趣表示**，能推荐 cold-start item。
- **与本项目关系**：**我们这条线的开山之作**。"生成 query 做推荐"的范式源头。我们 vs 它：它 beam search 出无明确语义的多 query，**我们是 4 个明确意图源 + RL + H2 + H3**。

### 15. GLoSS — arXiv:2506.01910 (2025) — 谱系
- **做什么**：GPT4Rec 的 dense 检索升级版。LoRA 微调的 LLaMA-3 生成 query → **dense 语义检索**（替代 BM25）→ sequential rec。
- **训练数据**：Amazon **Beauty / Toys / Sports**；leave-last-out + **full-catalog** + Recall@5/NDCG@5。
- **关键发现**：dense > BM25；cold-start 用户上表现好（Toys/Sports）；比 P5/GPT4Rec/LlamaRec/E4SRec 都强。
- **与本项目关系**：确认了"领域标准评估 = Amazon + leave-one-out + Recall@5/NDCG@5 + full-catalog"。我们的 Amazon 副战场直接对齐它。

### 16. Rec-R1 — arXiv:2503.24289 (2025) — **头号对标 / baseline**
- **做什么**：用 **GRPO** 训练 LLM 生成文本（query/profile/desc），用**下游推荐 metric(NDCG/Recall) 当 reward** 闭环优化。三任务：product search(ESCI/Amazon-C4)、sequential(Amazon Beauty 43,982 item)、re-ranking(ESCI)。
- **关键技术**：纯 rule-based reward（1 个 NDCG，无 reward model）；**不做 SFT**，直接从 Qwen-2.5-3B-Instruct GRPO；**Fact 1 证明 SFT 上限=GPT-4o**；RL 保留通用能力（SFT 在 IFEval 掉 27 分，RL 不降反升）。
- **与本项目关系**：**重叠最深，必须当 baseline**。"用 RL 生成 query 做推荐"是它的。它没做的=我们的空白：multi-意图(C1)、session 降权(C2)、可控 diversity(C3)、超出历史的意图。它自承"仅靠历史预测下一item 在语言空间难"→C2 切入点。详见 **§D.2**。

---

## 数据集对比

| 数据集 | 规模 | Session/时间戳 | Trending/Zeitgeist 信号 | Cold-start | Leaderboard | 4-源映射 | 清洗量 |
|---|---|---|---|---|---|---|---|
| **MIND-large** | 1M users / ~160K news / >15M impressions | ✅ impression session + 秒级 timestamp | ✅✅✅ 强（topic + Wikipedia entity + 时效） | ✅✅✅ 新闻天然 | ✅ AUC/MRR/nDCG | **低** | **小** |
| **MIND-small** | 50K users 子集 | ✅ | ✅✅ | ✅ | 同上 | 低 | 极小 |
| **KuaiRec** | 1,411 × 3,327, density ≈99.6% | ✅ + 45 daily 字段 | ✅✅ daily stats | ⚠ 池小 | ❌ | 中 | 小 |
| **KuaiRand-1K** | 1,000 users / 4.37M items / 11.7M std + 43,028 random over 7,388 items | ✅ + 12 种 feedback | ✅ daily stats | ✅✅ **random exposure = exploratory 金标准** | ❌ | **极适合 Exploratory** | 中 |
| **KuaiRand-27K** | 27,285 users / 32M items / 322M + 1.19M random | ✅ | ✅ | ✅ | ❌ | 大 | 中 |
| **Amazon Reviews 2023 (Movies_and_TV)** | 8.5M users / 757.8K items / 17.3M ratings | ✅ 秒级 | ⚠ 中（meta + bought_together，无 impression） | ✅ 5-core/0-core | ⚠ 社区 | 中 | 中 |
| **Amazon Reviews 2023 (全)** | 54.51M users / 48.19M items / 571.54M reviews / 33 类 | ✅ | ✅ helpful_votes | ✅✅ | ⚠ | 中 | 大 |
| **Amazon-M2 (KDD'23)** | 1.41M items / ~3.97M sessions / ~16.79M interactions / 6 locales | ✅ session 序（无显式 ts） | ⚠ 仅 product 属性 | ✅ Task3 cold-start | ✅ AICrowd | 中 | 中 |
| **MovieLens 25M** | 162K users / 62K movies / 25M ratings | ✅ ts + tag genome | ⚠ 弱 | ⚠ 难（≥20 rating） | ✅ 社区 | **难（无 impression）** | 小 |
| **Netflix Prize** | 480K users / 17K movies / 100M ratings | ✅ 日级 | ⚠ 弱 | ⚠ | ✅ | 难 | 小 |
| **Yelp Open (2025-01)** | ~1.99M users / 150,346 businesses / 6,990,280 reviews | ✅ 日级 | ⚠ check-in / Trends | ✅ 新商家 | ❌ | 难 | 中 |
| **Taobao UserBehavior** | ~987,994 users / 4,162,024 items / ~100M events (9 天) | ✅ 秒级 + 4 behavior | ⚠ category only | ❌ 元数据弱 | ❌ | 难 | 中 |
| **Spotify MPD** | 1M playlists / ~2.26M tracks / ~66M tracks-in-playlists | ⚠ 仅 modified_at | ❌ 无 play count | ✅ 10 个 cold-start 类别 | ✅ AICrowd | 中 | 小 |
| **H&M Fashion (Kaggle 2022)** | ~1.37M customers / ~105K articles / ~31.8M txns | ✅ 日级 | ✅ 强（时尚 turnover） | ✅ 新品 | ✅ MAP@12 | 中 | 小 |
| **Last.fm-1K** | 992 users / ~107K artists / 19,150,868 events 带秒级 ts | ✅ 秒级 | ⚠ | ❌ 池小 | ❌ | 难 | 小 |
| **Last.fm-360K** | 359,347 users / 294,015 artists / 17,559,530 tuples | ❌ 无 ts，只有聚合 count | ❌ | ⚠ | ❌ | 不适合 | 小 |

### Top 3 推荐

#### 🥇 主战场：MIND-large（验证 H1 + H2 + H3）
4 个源都有自然对应物：
- **Trending** = 当前 1h 窗口内全局 click 率 top-5% 的 news（用 `impressions.tsv` 聚合）。
- **Personalized** = 用户 history 中 category/entity top-k 偏好对应的 news。
- **Exploratory** = 用户 history 中**未出现**的 category 中被点击的 news（"novel category click"）。
- **Zeitgeist** = 发布时间在 1-24h 内且 Wikipedia entity 出现 burst（day-on-day spike）的 news；MIND 自带 Wikipedia entity + KG embedding。

Impression session 天然存在（history + 当前 impression + 点击标签 = H2 所需的长期 profile + 短期 session）；新闻 inherent cold-start；category 标签明确（约 17 个一级）便于算 ILD；公开 leaderboard。

#### 🥈 辅助：KuaiRand-1K（验证 Exploratory 源 + 无偏 reward）
43,028 条随机曝光交互的 click 是 explore reward 的金标准——不受当前 policy 偏置，可作 unbiased exploratory target，也用于 Counterfactual Inference 实操。

#### 🥉 同生态验证：Amazon Reviews 2023 — Movies_and_TV
与 Prime Video 直接同生态；metadata 丰富；标准 5-core split + 时间戳。**缺点**：无真正 impression，只有 review（positive feedback），H2 session-shift 验证较弱。

---

## 可执行训练方案

### 方案 A（推荐）：Qwen2.5-1.5B + GRPO on MIND

#### A.1 数据构造
- **原始**：MIND-large `behaviors.tsv`（impression session）+ `news.tsv`（标题、摘要、category、Wikipedia entity）。
- **用户长期 profile**：取 history，LLM 一次性生成 NL profile 摘要（LLM-TUP 范式）；缓存。
- **session state**：当前 impression 之前 30 分钟内的 clicked news 标题列表。
- **Diversity vector**：训练时随机 sample d ∈ {0.1, 0.3, 0.5, 0.7, 0.9}，编码为 control token `<div:0.3>`。
- **外部上下文（per-time，全用户共享，预计算缓存）**：
  - **TRENDING CONTEXT**：在每个 impression 时刻 t，用 `[t-1h, t]` 窗口算全局 click 率 top-5% 的 news pool，把其 category/标题摘要聚合成一段文本（如 "Top trending: politics (impeachment), comedy (The Bear)…"）。**每小时算一次即可，所有用户共享同一份。**
  - **ZEITGEIST CONTEXT**：用 `news.tsv` 的 Wikipedia entity，算当天每个 entity 频次 vs **前 3 天**日均，列出 burst entity（≥ 3×、且今日 ≥2）作为事件 context（如 ["California Wildfire", "Emmy Awards"]）。**每天算一次**（与 §D.5b 的 Zeitgeist target 同一套统计）。
  - **复用关系**：这两个 context 的统计量与下面 4 源 target 的 Trending/Zeitgeist 定义**完全同源**——一套统计同时产出 target（监督信号）和 context（输入）。
- **4 源的 ground-truth target items（关键，精确算法见 §D.5b）**：
  - **Trending target**：当前 impression 时刻前 1h 内全局 click 率 top-5% 的 news 中，被该用户点击的。
  - **Personalized target**：被点击 news 中 category 落在用户 history top-3 category 的。
  - **Exploratory target**：被点击 news 中 category 不属于用户 history top-5 category 的（"novel category click"）。这是 H1 的关键创新点。
  - **Zeitgeist target**：被点击 news 中发布 < 24h 且 entity 当天 burst（今日新出频次 ≥ 3× **前 3 天**日均、且 ≥2）的。
- **SFT 伪标签构造（分层质控，质量靠 retrieval recall 这个客观裁判保证，不靠 GPT 主观）**：
  - **核心 insight**：质量不在"生成瞬间"保证（GPT 凭空编，语义合理 ≠ 检索得准），而在"筛选时"保证 —— 我们有客观裁判 `retrieval recall`（用真实 target items 自动打分，确定性、无需人工）。
  - **主力｜方案 2（从 target 反向构造，便宜且 recall 天然不差）← 已实现，且为当前默认教师**：取该源 target news 的 title/category/subcategory/entity/keywords，抽可迁移的检索信号压成一条 internal query。query 从"答案"反推，recall 几乎必然不差；但它不是用户搜索句，可以是长关键词/实体/类目组合。
    - **实现 = `src/gen_llm_queries_target.py`（`config_sft.yaml: teacher_generator: "target"`，默认）**：输入**只给一个 moment 的 next-5 真实点击新闻**，每条标注它命中的意图（一条新闻可同属多个意图），**不给 PROFILE/SESSION/CONTEXT**；教师为**每条新闻**产出 3 个 div（`high`/`medium`/`low`）query。这是**显式蒸馏**——教师看着答案造伪标签（强伪标签器，非上线 policy），student 训练/评估仍只看 profile/session/context、不碰 target。
    - **反平凡抄袭**：教师看得到标题，但不能把标题原样作为唯一 query；允许抽取可迁移实体/关键词/类目组合，避免机械复述导致 student 学不到（student 看不到 target 标题）。**无 floor**：某意图在 next-5 无点击则该 moment 不产该意图 query（#query/意图 ≈ 该意图被点新闻数），天然实现动态分配。
    - **旧的 `gen_llm_queries.py`（`teacher_generator: "input"`）保留为可切换备选**：一次 call/moment 出 4 意图 × 3 div。⚠️ 它**并非真正 input-only**——personalized←profile、trending←CONTEXT，但 **exploratory/zeitgeist 实际从 `target_*` 类目反构**（`:112`/`:119`），只是被洗成类目词、不喂标题。两套教师共用 `sample_moments`，覆盖同一批 moment，可 head-to-head 比较。
  - **补充｜方案 1（GPT-4o 广撒网，只在方案 2 效果差的样本上补）**：每样本生成 N=8 候选，过当前冻结 retriever（BM25/BGE/hybrid）算 recall，只留 recall 最高的。**GPT 主观质量不重要，recall 是最终裁判。** 只补差样本以省 API 成本。
  - **统一裁判**：所有候选都过 `recall ≥ baseline` 筛选。**瓶颈不在 GPT，而在 4 源 target 拆得准不准 + retriever/doc 表示是否匹配 query** —— 这把"怎么造好 query"（主观、难）转移到"怎么拆好 target / 怎么构造检索文档"（可测的工程问题）。
  - **规模**：有 recall 筛选保底，**5-10K 高质量样本可能就够**（Instruct 模型 + LoRA 学得快），不必硬凑 50K。
  - **SFT 不需完美**：只需"比随机好、给 RL 一个非 0 起点"；真正的质量提升在 RL 阶段。
- **位置 debias**：用 IPS 估计 impression position propensity；reward 时 reciprocal-position 权重。简单替代：仅用 position ≤ 10 的样本。
- **切分**：按时间——前 4 周 train，第 5 周前 5 天 val，第 5 周后 2 天 test。Cold-start sub-test：history < 5 clicks 单独划出。

#### A.2 模型
- **Generator policy**: Qwen2.5-1.5B-Instruct。
- **Retriever**: 冻结、可配置。主线同时评估 **BM25 / BGE / hybrid**：
  - **Doc text**：MIND news 用 metadata-enriched 表示 `category + subcategory + title + abstract + entity_labels`；
    category/subcategory 是真实 metadata，线上可用，不是 target leakage。
  - **BM25**：适合 internal query 的词面/entity/category 匹配，可做字段加权（category/subcategory/title 权重高于 abstract）。
  - **BGE**：保留 semantic recall 能力，适合自然语言 query。
  - **Hybrid**：归一化 BM25 与 BGE 分数后加权融合，作为默认候选。所有 retriever 都冻结；RL 只更新 generator。
- **Reward model（可选）**：直接用 retrieval recall 作 scalar reward。

#### A.3 SFT warm-start
- **Prompt 模板（含外部上下文字段）**：
  ```
  [USER PROFILE] {long-term profile summary}
  [SESSION] {recent 30-min clicks}        H2: profile/session 都在 prompt 里，policy 自行权衡（无额外 token）
  [DIV] <div:low>                          H3: 调用方指定的输入 token（SFT 数据用 high/medium/low 三档；H3 RL 阶段可细化为连续扫描）
  [TRENDING CONTEXT] {全局 top trending 类目/标题, 预计算, 每小时更新}
  [ZEITGEIST CONTEXT] {全局 burst entities/events, 预计算, 每天更新}
  [SOURCE] {Trending|Personalized|Exploratory|Zeitgeist}
  → Generate an internal retrieval query:
  ```
  - **H2 不靠额外 token**：PROFILE 与 SESSION 都在 prompt 里，policy 通过 attention 自行权衡；RL recall reward（基于本 session 真实点击）教它在两者矛盾时偏向 session。详见 §C.1。`<div>` 是唯一的控制 token（H3），因为 diversity 是外部指令、无法从其它字段推出。
  - **为什么必须加 context 字段**：Trending/Zeitgeist 本质是**外部的、时变的信息**，无法从 profile/session 推出。不喂外部 context，模型生成 Trending/Zeitgeist query 时只能 (a) 从 profile 瞎猜 → 退化成 Personalized，或 (b) 从训练数据背的旧热点编造 → 过时内容。两种都错。
  - **各源吃哪些输入**：
    - **Personalized / Exploratory**：主用 PROFILE + SESSION，context 字段可留空。
    - **Trending**：用 TRENDING CONTEXT + PROFILE（从全局热门里挑"这个用户会感兴趣的热门"，呼应 trending target = `trending_pool ∩ 该用户点击` 的个性化定义）。
    - **Zeitgeist**：用 ZEITGEIST CONTEXT + PROFILE（从 burst 事件里挑"这个用户会关心的时事"）。
  - **信息流原则**：个性化信息（profile/session）是 **per-user**，外部信息（trending/zeitgeist）是 **per-time**，必须分别注入。per-time context 全用户共享，可预计算缓存（trending 每小时、zeitgeist 每天），工程上很省。
- Target：单条 sub-query（4 个 source 各做一次 forward）。
- 超参：lr=1e-5, batch 64, 3 epochs, BF16, LoRA r=16 in attention（可关）。
- 在 val set 上 recall@20 应已 ≥ "flat profile retrieval" baseline。
- **Internal query 不是用户搜索句**：输出可包含 compact keywords、entities、category/subcategory、短语和必要的自然语言片段；
  不需要像用户会输入的完整句子，也不展示给用户。约束是：(1) 只用输入侧可得信息，不能偷 target；
  (2) 每个 source 的 query 要服务该 source，不能四源塌成同一个大词包；(3) 长度以 recall 和 drift 控制，不是越长越好。
- **关于 Instruct 模型的 SFT（重要澄清）**：Instruct 版已做过通用 instruction tuning，但**不能替代本项目的 SFT** —— 它不知道"什么样的 internal query 对当前 retriever 检索得准"（retrieval-aware ≠ 通顺），不认识我们的 prompt 格式/source 语义/diversity token，且输出分布离任务太远会让 RL 直接 reward 全 0 而崩。Instruct 的帮助是让 SFT **可轻量化**：
  - 数据量小（5-10K 够，见 A.1）、用 LoRA（r=16，不全参）、epochs 少（2-3，看 val recall 收敛即停，**别 overfit 把通用能力训没**）。
  - KL 锚点用 **SFT 后**的模型（锚到"已懂任务"的模型比锚到原始 Instruct 更有意义）。
- **可做的消融｜SFT 必要性**：(1) Instruct→few-shot 直接推理[下界]；(2) Instruct→few-shot→直接 RL（skip SFT，LeReT 路线，KL 锚原始 Instruct）；(3) Instruct→SFT→RL[主方案]。比 (2) vs (3)：差不多 → SFT 可省（有用发现）；(3) 明显好 → 证明 SFT 必要。成本低、对工程决策有用，值得写进报告。

#### A.4 Reward 设计（最关键）
- **主 reward**: `R_recall(s) = Recall@K(retrieved | target_items[s])`，K=20，per source。retrieved 由冻结 BM25/BGE/hybrid retriever 给出；Position-debiased，weighted by 1/log(rank+1)。
- **辅助 reward**：
  - `R_div = 1 − cos(emb(q_s), emb(profile_top_k_items))`，对 Exploratory 源 ≥ 0.3 加 bonus。
  - `R_format = 1` if 合法 internal query + 长度合理（先用 5-40 tokens；允许 keyword/entity/category 组合，不要求完整 NL）。
  - `R_cross = −max_{s'≠s} cos(emb(q_s), emb(q_{s'}))`（4 query 互不重复，对 H1 关键）。
- **Diversity-conditioning reward (H3)**：`R_followdiv = 1 − |ILD(retrieved) − d_target|`。
- **总 reward**: `R = R_recall + 0.2·R_div + 0.1·R_format + 0.2·R_cross + 0.3·R_followdiv`。归一化每分量到 [0,1]；running mean/std 做 reward whitening。

#### A.5 RL 阶段（GRPO 推荐）
- **算法**：GRPO（无需 critic 省显存；4 source 输出天然 group）。⚠ 选 GRPO 是工程理由，**PrLM 未做 GRPO vs PPO 实证**，方案 B 保留 PPO 备选。
- **Group 设计**：对每个 (profile, session, diversity) prompt，sample 4 sources × 4 trajectories = 16 samples，组内 normalize advantage。
- **KL constraint**：β_KL = 0.05 against SFT model（≥0.2 限制 exploration；<0.01 模型崩）。
- **Exploration**：temperature=1.0, top-p=0.95（训练）；推理 0.7/0.9。Entropy bonus = 0.01。
- **超参**：lr=5e-7，rollout batch=512, mini-batch=64, 1 epoch/update, 1000-2000 steps。
- **稳定性**：reward clipping ±5σ；grad clipping ≤ 1.0；val recall@20 每 100 step，连续 3 次下降 early stop；freeze BGE。

#### A.6 评估
- **Offline metrics**: Recall@20, NDCG@20 per source + aggregated；**ILD**；**Source alignment score**。
- **验证 H1**：baseline 1 (flat + BM25)、2 (flat + BGE)、3 (DMQR-style 4 prompt-engineered)、4 (AMER-style multi-vector)、5 (SFT only) vs Ours (SFT+GRPO)。预期 Ours > 5 > 4 ≈ 3 > 2 ≈ 1。
- **验证 H2（分桶 + ablation，见 §C.3）**：在 cold-start (history<3) 与 session-shift (history cat ≠ session cat) 桶上，Ours 应显著高于 flat；**关键证据是 −session ablation（去掉 `[SESSION]` 字段）在这两桶掉得最狠**（§B3-d）。聚合指标看不出 H2，必须分桶。H2 不引入 `<rely>` token / clamp 干预（见 §C）。
- **验证 H3**：扫描 `<div>` ∈ {0.1…0.9}，每档算 (Recall@20, ILD) 配对画 Pareto frontier，对比 fixed-d retrain。参照 CCBQP 可视化范式。**额外**：`R_followdiv` 的 follow error `|ILD−d_target|` 应随训练下降（证明 token 真被 policy 听进去了）。
- **Off-policy eval**：IPS estimator 估 CTR 提升（paper 7）。KuaiRand-1K 的 43,028 条 random-exposure 做 unbiased 验证。

#### A.7 工程实现
- **Framework**：**verl**（GRPO 原生、rollout/training 分离）或 OpenRLHF。**不推荐 TRL**（GRPO 实现有 mem/throughput 问题）。
- **GPU**：SFT 4× A100 80G（1.5B + LoRA）；RL 8× A100 80G，4 天 2000 steps。
- **训练时长**：SFT 1 day；RL 3-5 days。
- **Pitfall**：
  1. **Reward hacking**：generator 可能生成含 target title 子串的 query 直接命中——训练时 mask 掉含 target title 的 sample（Nogueira & Cho 2017 靠限制 vocabulary 解决类似问题）。
  2. **Mode collapse 到 single source**：必加 `R_cross`（Pep 警告 RL policy 可能 collapse）。
  3. **SFT 伪标签噪声**：过滤 recall ≥ baseline 后再训。
  4. **KL collapse**：先 β_KL=5e-2，monitor KL trajectory。

### 方案 B（更激进）：Llama-3.2-1B + PPO + 增强 reward model
- Base: Llama-3.2-1B-Instruct（更小，英文偏向强，匹配 MIND 英文新闻）。
- **PPO** 而非 GRPO：保留 critic，更精细 advantage。
- **Learned reward model**（参考 PrLM）：contrastive RM 对 (query, retrieved, target) 打分，减少 recall 稀疏问题。
- Trade-off：成本 1.5x，reward smoother。**适用**：per-source target items < 3 时优选。

### 方案 C（最小成本）：Phi-3-mini-3.8B + REINFORCE + 无 RM
- Base: Phi-3-mini-3.8B（quality 高，显存翻倍）。
- **REINFORCE with baseline**（moving avg），无 critic 无 RM。
- 仅 retrieval recall reward。
- **优点**：< 200 行代码；**缺点**：方差大，需 5000+ steps。
- **适用**：1 周交付的 minimum viable demo。

### 三方案对比

| 方面 | 方案 A (GRPO) | 方案 B (PPO+RM) | 方案 C (REINFORCE) |
|---|---|---|---|
| Base model | Qwen2.5-1.5B | Llama-3.2-1B | Phi-3-mini-3.8B |
| RL 算法 | GRPO | PPO | REINFORCE |
| Reward | recall + 4 aux | recall + learned RM | recall only |
| 显存 | 8×80G | 8×80G | 4×80G |
| 训练时长 | ~5 days | ~7 days | ~3 days |
| 实现复杂度 | 中 | 高 | 低 |
| 预期 lift over SFT | +5-12% recall | +6-15% recall | +2-7% recall |
| H3 支持 | 强 | 强 | 弱 |

**推荐 A 作主 deliverable，C 作 1-week MVP。**

---

## 关于"4 条 query 怎么生成"的设计决策（补充）

proposal **未规定** 4 条 sub-query 是一次联合生成还是分 4 次独立生成——只规定了 output 必须 per-source、必须解决 source collapse、必须一个 ≤1B policy。这是留白，是可做 contribution 的设计点。建议：

- **SFT 阶段 → 独立生成**（带 `[SOURCE]` 字段）：实现简单、数据干净。
- **RL 阶段 → 认真考虑联合生成**（一次输出 4 条，autoregressive，参考 AMER）：模型生成第 i 条时能看到前面的，从根上避免重复，比 `R_cross` 惩罚更直接。坑：credit assignment 变难、order bias（训练时随机打乱 source 顺序缓解）、格式解析脆弱（用 JSON/固定前缀 + format reward）。
- **做成 ablation**："独立+R_cross" vs "联合生成"——直接验证 H1 的 source-collapse claim，是有价值的实验。

---

## §B 数据 Balance 与实验严谨性（⚠️ 工程细节，非 contribution）

> **定位声明**：本节全部内容是"**支撑 C1/C2/C3 实验成立的方法**"，**不是** paper 的 contribution。写 paper 时按 §0.3 的方式分散到 Method 子句 / Implementation / Evaluation setup / Appendix，**不要单列成一节当卖点**。但工程实现时这些是成败关键——比 RL 算法选型还关键。

### B.1 两个独立的 balance 问题

| | 问题 | 本质 |
|---|---|---|
| **Balance A** | 4 源命中集中在某一种（通常 Personalized），其它源 recall=0 被 filter，但"本次没命中 ≠ query 没价值" | **源之间** label 不均衡 |
| **Balance B** | 大部分用户延续 profile，cold-start / session-shift 样本稀缺，H2 验证子集太小 | **场景之间** 样本不均衡 |

核心原则：**自然 logged data 的分布 ≠ 训练目标想要的分布**。直接用自然分布训练 + 聚合评估 → 模型 collapse 到多数场景（Personalized / 延续型），而 proposal 真正要解决的恰是少数场景。

### B.2 Balance A 的解法（源之间）

**关键区分**："用户本次没有 X 源的行为" ≠ "X 源的 query 写得差"。混淆这两者会把模型训成 source collapse（反而训出 proposal 要解决的病）。

- **B2-a｜N/A vs 0**：判断一条 query 好坏用**源内条件 recall**，不用全局 recall。先判断本 session 有没有该源的 target：
  - 没有 → 标 **N/A（不适用）**，不计入该源 reward（**不是 0 reward**），也不参与该源 label 构造。
  - 有 → 才用来训练/评估该源 query 的质量。
  - ⚠️ **但"源内子集"本身可能太小**（尤其 Exploratory）：用源内 recall 是对的，但若该子集只有几百条，oversample 也只是重复这几百条 → overfit。这是单纯 B 平衡治不了的"信息量"问题，见 **B2-e**。
  - （写 paper：放进 reward 定义，一句话。）
- **B2-b｜per-source 归一化 reward**：Personalized 天然 recall 高、Exploratory 天然低；不归一化 RL 会偏向"易得分"的源。用每源自己的 running mean/std 做 z-score，让"Exploratory 命中 1"和"Personalized 命中 3"可比。**GRPO 的 group-relative advantage 天然在源内比较，正好契合。**
- **B2-c｜分层采样**：构造 batch 时按源分层，对稀缺的 Exploratory oversample、对过剩的 Personalized undersample/reweight。
- **B2-d｜辅助 reward 救"行为对但没命中"**：一条 Exploratory query 即使本次 recall=0，若检索结果 category-novelty 高（确实探索了），它在 `R_div` 上得分非 0 —— 这就是辅助 reward 的意义：给"行为正确但本次没命中"的 query 一个非 0 信号。
- **B2-e｜Exploratory 信号稀缺是 exposure bias，不是用户不爱探索（关键，oversample 治不了）**：标准 logged data 里探索信号少，根因是**线上系统本来就很少给用户推探索性内容**（它也在推 profile 近邻），用户没机会表现探索行为。所以 oversample 只是重复那少数样本（overfit），补不了**信息量绝对不足**。分层解决：
  - **① 换无偏信号源（最根本）**：Exploratory 的 target / 评估优先用 **KuaiRand 的 43,028 条 random-exposure subset** —— 随机曝光上的 click 是无偏探索信号，绕过了 exposure bias。**这是补"信息量"，不是 oversample 的重复。**
  - **② 放宽 target 为连续 novelty（扩信号面，也是更好的建模）**：别用 binary "category 完全不在 history top-5"，改用 `novelty_score(click) = 1 − 该 category 在 history 的占比`。所有 click 按 novelty 加权 → "轻度探索"（如悬疑老用户点了悬疑+喜剧混合剧，novelty≈0.5）也算信号，样本量大增，且更符合"探索是连续的"这一事实。
  - **③ 用负样本/反事实**：用户被随机推了新 category 却划走 = "这个方向他不感兴趣"。配合 ①，正负样本一起用，不只靠稀缺的正样本。
  - **④ 调整成功判据（诚实兜底，见 B.4）**：不要求 Exploratory 绝对 recall 高，只要求 (a) 相对自己的 baseline 显著提升，(b) 检索结果 category-novelty 显著高于其他源（用 `R_div` 而非 recall 证明它真在探索、没退化成 Personalized）。**即使 recall 因稀疏不漂亮，只要 novelty 高且不退化，H1 的"source 不崩塌"就成立。**
  - **方法论叙述（写 paper 用）**："由于探索性行为在标准 logged data 中存在 exposure bias，我们在 KuaiRand 随机曝光子集上专门验证 Exploratory 源。" 这是**方法论严谨**，不是 workaround —— 不同源适合在不同数据集上验证（Personalized/Trending/Zeitgeist → MIND；Exploratory → KuaiRand random-exposure）。

### B.3 Balance B 的解法（场景之间）

- **B3-a｜受控 cold-start simulation**：不依赖自然稀缺的真新用户。从正常用户**人为截断 history**（只留前 1-3 click），用其后续真实 click 当 target → 可从海量正常用户**合成**任意多 cold-start 样本。这是评估 H2 的标准做法。
- **B3-b｜session-shift 子集按定义筛**：筛 history 主 category 与当前 session category 显著不同的 session。MIND 有明确 category 标签，机械可批量。注意：MIND-large >15M impression，即使 shift 自然占比 5% 也有 ~75 万条，**绝对数量够，问题是要主动筛**。
- **B3-c｜训练 oversample、评估用自然分布**：训练 batch 故意提高 cold-start/shift 比例（如 5%→25%）让模型学够；但**评估必须用自然分布或分桶报告**，否则虚高。
- **B3-d｜分桶报告（C2 的证明手段，见 §0.4）**：绝不只看聚合 Recall@20（会被 80% 延续型主导，H2 提升被稀释）。分桶：

  | 桶 | Recall@20 | 样本占比 | H2 期望 |
  |---|---|---|---|
  | 全体（自然分布） | — | 100% | 主导聚合，看不出 H2 |
  | 延续型 session | （较高） | ~80% | 基本持平 |
  | session-shift | （应显著↑） | ~15% | **H2 在此显著提升** |
  | cold-start | （应显著↑） | ~5% | **H2 在此显著提升** |

  **H2 成功的判据**：不是"聚合涨"，而是"shift 桶和 cold-start 桶显著涨，且 -session ablation 在这两桶掉得最狠"。每桶几千条即可做统计。

### B.4 诚实的成功标准（caveat）

Exploratory 源和 cold-start 场景的信号本质上比 Personalized 弱、噪声大。**不应期望它们绝对指标追上 Personalized。** 合理判据：
- **相对自己的 baseline 有提升**（Ours-Exploratory > flat-Exploratory），而非追上 Personalized 绝对值。
- H2/H3 的提升体现在**子集对比**和 **ablation 差值**上，不在聚合数字上。

---

## 行动建议（8 周）

- **第 1-2 周**：跑通 MIND-small pipeline；实现 4-source target + 两个 context 的构造脚本；run baseline 1-3。Threshold：每源平均 ≥ 5 target items per user-session 才继续。
- **第 3 周**：GPT-4o 生成 SFT 伪标签 5K；过滤；SFT Qwen2.5-1.5B。Threshold：SFT 后 val Recall@20 ≥ baseline 3 才继续。
- **第 4-6 周**：方案 A（GRPO），先 MIND-small 再 MIND-large。Threshold：RL 后 aggregated Recall@20 提升 ≥ 5% 算成功，≥ 10% 算 paper-grade。预期 lift 5-15%（接近 Nogueira & Cho 2017 的 5-20% relative）。
- **第 7-8 周**：H2/H3 ablation；加 KuaiRand-1K 验证 Exploratory 无偏 reward；写报告。

**改方案触发条件**：GRPO 在 1.5B 不稳定（KL spike、reward variance > 0.5）→ 降到方案 C demo + 方案 B production-grade。H3 扫描 ILD-recall trade-off 不显著（< 0.05 range）→ diversity token 更细离散化或用 continuous embedding 注入。

---

## 实测结果（MIND-small）—— 当前系统的真实表现

> 本节是 implementation 的实测结果：完整 pipeline 跑通、baseline/metric 体系落地、
> 在 MIND-small 上训出并评估了 policy。**核心假设 H1 经真实数据验证、稳健成立**；同时有一个
> **关键发现**——当 base 已强而 teacher 偏弱时，"模仿式 SFT"对强 base 无正收益，因此当前路线
> 以"**直接用 recall 信号强化（RL）**"为主引擎。

### 1. Pipeline 全景

```
① 用户画像  build_profiles.py(Bedrock)   MIND 历史 ──Sonnet-4.6 总结──► PROFILE(~80词)  5,000 用户·0 失败
② 组装输入  build_sft_inputs/conflict     每 moment 拼 [PROFILE][SESSION≤3][CONTEXT 热门+时事]
                                          label = next-5 真实点击, 按 4 意图打标  →  125,681 moment
③ 教师 query gen_llm_queries.py(Bedrock)  一次 call/moment → 4 意图 × 3 div(0.8/0.5/0.2)
   〔下方实测用的旧 input 教师〕         personalized←profile, trending←CONTEXT,
                                          exploratory/zeitgeist←target 类目反构(非纯 input)
④ 训练集    assemble_sft_verl.py          每行=(moment×intent×div) chat, loss 只算 assistant
                                          按用户隔离: train 24,012 / val 1,488 / test 2,856(159 held-out 用户)
⑤ SFT 训练  run_sft_verl.sh(verl,8×A100)  Qwen3-4B-Instruct-2507 + LoRA(r16) + FSDP, 3 epoch/279步/~37min
⑥ 评估      eval_sft_model.py(冻结 retriever) B3 floor → Base 0-shot → Teacher → SFT → B4 oracle
```

接口与 design 一致：JOINT（一条样本列出全部 4 意图）、next-5 跨屏目标、动态分配（每意图
`clamp(命中次数,1,3)` 条、下限 1 防塌缩）、画像用 LLM 总结的 `profile_nl`。两个 system prompt
（教师批量生成 / policy 单条生成）见 `updates_0623.md` 附录。

> ⚠️ **本节实测数字用的是旧的 input-based 教师**（`teacher_generator: "input"`）。**当前默认教师已切换为
> target-based 蒸馏**（§A.1 方案 2，`gen_llm_queries_target.py`）；切换缘由（旧教师的半泄露问题）与新教师
> 设计见 `updates_0630.md`。下方 §5 的 base/teacher/SFT 对比结论（teacher 弱于 base、模仿式 SFT 无正收益）
> 不受影响，反而进一步支持"换用 recall 天然更高的 target 蒸馏教师 / 直接上 RL"。

### 2. Baseline 与 Metric 体系

**Baselines**：B1 flat-profile 单 query(BGE/BM25/hybrid) · B2 Rec-R1 长 query(BM25，其原生) · **B3 模板 floor**
（每意图一句手写模板，`{类目}` 只从输入侧 profile/context 填，不看 target）· **B4 oracle ceiling**
（从真 target 类目反构）· **Base zero-shot 对照**（同 Qwen3-4B、同 prompt、同 div，唯一差别 = 是否经我们的数据训练），
用于区分"模型本身能力"与"训练增益"——这是 LoRA 训练应有的标准对照。retriever 不统一——各方法用各自原生形式，
公平性靠**同 top-K + 同 ground-truth**。

**两个 metric × 两个协议**（公式见 `sft_design_decisions.md` Decision 2.6）。
**分母永远是 ground-truth click 数，不是生成的 query 数**；query 多条时做 **union**（任一条把某 click 召回 top-K 即算命中）：
- **Metric 1（per-source 微观 recall）**：每意图各算各的。分母 = 该意图自己的 target click 数；**分子 = 该意图的 N 条 query union 召回**（policy 本就 multi-query/意图，见 §A.1）→ 证明*每个意图不塌缩*。
- **Metric 2（aggregate 总覆盖）**：分母 = 整个 moment 的 next-5 全集 click 数。**MULTI = 全部 4 意图 × 各 N 条 query 全 union**；**SINGLE = 只用 personalized 那一路的 N 条 query union**（模拟"现有单目标系统就一路 query"，但条数与 MULTI 对齐以控变量）→ 证明*多意图 > 单目标*（H1）。
- **Protocol A（当前屏 rerank）**：target = 当前屏点击，pool = 当屏 ~24 候选，对标 Rec-R1/GLoSS。
- **Protocol B（未来屏 rerank）**：target = next-5（严格 `i+1..`，**不含当前屏**），每条点击回它**自己源 impression 的池**里排，承载多意图叙事。
- 主推对角线 **1-A**（每意图不塌缩、与 Rec-R1 可比）和 **2-B**（多意图覆盖优势只在跨屏显现）。
- 注：A、B **都是 rerank**（在真实 impression 的 ~24 候选里排序，非全库 retrieve）；`@1/3/5/10` 是检索深度 top-K，与 next-K 正交；同协议下 M1、M2 用同一套 target。
- ⚠️ **下方实测表是旧的「每意图单条 query」口径跑的**；multi-query union 口径（N=5，三方同 N）的代码已改好（`eval_sft_model.py`，2026-06-29），**待重跑刷新**——见 `updates_0630.md`。

### 3. 真实结果

**Metric 1 / Protocol A（per-source R@1，每意图取最优 div）**

| 意图 | B3 floor | **Base 0-shot** | Teacher | **SFT** | B4 oracle |
|---|---|---|---|---|---|
| Personalized | 0.068 | **0.214** | 0.168 | 0.180 | 0.226 |
| Trending | 0.070 | **0.260** | 0.097 | 0.093 | 0.263 |
| Zeitgeist | 0.079 | **0.193** | 0.129 | 0.171 | 0.243 |
| Exploratory | 0.125 | 0.100 | 0.106 | **0.125** | 0.319 |

- **base 模型本身已很强**（多个意图接近 oracle）；**SFT 略低于 base（3/4 意图）**。
- 根因：**Teacher（Sonnet-4.6）各意图 R@1 普遍低于 base**（Trending 0.09 vs 0.26）——强 base 模仿弱 teacher 被往下拽，经典的"teacher 弱于 student 时蒸馏有害"。

**Metric 2 / Protocol B（aggregate R@5，多意图 vs 单目标 = H1）**

| 方法 | MULTI（4 意图） | SINGLE（单 query） | 倍数 |
|---|---|---|---|
| B3 floor | 0.500 | 0.337 | 1.48× |
| Base 0-shot | 0.585 | 0.421 | 1.39× |
| Teacher | 0.626 | 0.390 | **1.61×** |
| SFT | 0.592 | 0.395 | 1.50× |
| B4 oracle | 0.627 | 0.447 | 1.40× |

→ **不论用哪个模型当 policy，多意图 union 的总覆盖都 ~1.4–1.6× 碾压最佳单 query。这就是量化的 H1：
一个再好的单一目标也盖不住并存意图**——且该结论是**接口层面**的事实，不依赖 SFT 是否成功，稳健。

### 4. 当前路线

1. **数据质量靠 self-distill 保证**：监督信号必须 ≥ base，因此 SFT 标签用 **self-distill / 拒绝采样**——用 base 多采样 → 冻结 retriever 打 recall 分 → 只留高于 base 平均的样本当 SFT 标签（STaR 思路），使监督信号天然 ≥ base。
2. **模型用 ~2B**：proposal 设定 ≤2B，policy 用 ~2B（Qwen3.5-2B，需处理它与 verl 0.9 逐-turn 渲染的 chat-template 兼容），降低 RL rollout 成本。
3. **RL（GRPO）是主引擎**：base 离 oracle 仍有大 gap（Exploratory 0.10→0.32），而 **RL 不需要 teacher**——直接用冻结 retriever recall 当 reward 奖励高召回 query，不受"teacher 弱于 base"约束。起点可 base 直上，或经轻量 SFT。

> **SFT 的定位**：SFT 是 warm-start，但其**前提**是监督信号 ≥ base——当 base 已强而 teacher 偏弱时，模仿式 SFT 无正收益，此时应让位给"直接用任务信号（recall）强化"。warm-start 的价值不在于必跑，而在于提供一个 ≥ base 的起点。worked example 见 `updates_0616.md`。

---

## Caveats

1. 2026 年文献（ProEx, Pep, IDProxy, CCBQP）arXiv ID 较新，design phase 前再 double-check 完整 PDF。
2. Amazon Reviews 2023 无 impression / clickstream，只有 positive review，H2 session-shift 验证较弱；以 MIND 为主验证 H2。
3. MIND license 是 Microsoft Research License Terms，仅限研究；prod 化前单独签 license 或用 internal data 替换。
4. CoRec token-control 在 reranker 验证而非 generator，移植需消融。
5. GRPO group 设计在已有工作中是在 reasoning 场景（同 prompt 多 trajectory）下验证的；"4 source 各采样" 的 cross-source group 需小样本验证。备选：改 same-source 内部 group。**PrLM 未做 GRPO vs PPO 对照**，选 GRPO 是工程依据。
6. Reward hacking on recall 是 Nogueira & Cho 2017 就 acknowledge 的；必加 R_cross + 人工抽检 100 query 看是否退化为关键词 stuffing。
7. Off-policy evaluation 复杂：logged data 被当前 policy 偏置，严格 IPS 需 logging propensity（公开数据集常不可得）。退而用 KuaiRand-1K 的 random-exposure subset，或 Jeunen 2025 的近似 propensity。
8. PBR 的 "up to 10% gains on PersonaBench" 来自社媒推介帖，强引用前查论文 Table。
9. **Temporal leakage（外部 context 构造的关键警示）**：Trending/Zeitgeist context 既是输入也涉及时间统计，训练时**必须只用时刻 t 之前的数据**算 context（严格 `window = [t-1h, t]`，不能越界）。最易踩的坑：用整天的 click 算"那一小时的热门"，会泄露未来信息，线上效果暴跌。训练与推理的 context 构造方式必须一致——训练时回放历史统计，推理时用实时 feed。
