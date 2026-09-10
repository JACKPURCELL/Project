# Weekly Report (9/1 – 9/8)

## 1. Related Work 补充：Intent-aware 检索文献

### 1.1 文献来源

关于 "intent 检索是否有先例" 的追问，系统性检索了 intent-aware retrieval / recommendation 文献，按类别整理如下：

| 论文 | 会议/年份 | 类型 | 跟我们的关系 |
|------|----------|------|------------|
| [Jannach & Zanker, Intent-Aware RS Survey](https://dl.acm.org/doi/10.1145/3700890) | ACM TORS 2024 | 综述 | 说明 intent-aware rec 是已有研究方向，不是我们凭空造的概念 |
| [Mehrotra et al. (Spotify)](https://dl.acm.org/doi/10.1145/3308558.3313613) | WWW 2019 | 显式 intent 建模 | 6 种音乐 intent，用来预测满意度；single intent per session |
| [Bénédict et al. (Videoland)](https://dl.acm.org/doi/full/10.1145/3606375) | ACM TORS 2023 | 显式 intent 建模 | 8 种视频 intent（explorative vs decisive），复制 Mehrotra 方法论 |
| [Shi & Ghedira](https://dl.acm.org/doi/10.1145/3019612.3019761) | SAC 2017 | 显式 intent 建模 | 4 种电商 intent，clickstream 预测后 switching hybrid；有 field test |
| [Kapoor et al.](https://dl.acm.org/doi/10.1145/2792838.2800172) | RecSys 2015 | 显式 intent 建模 | 音乐 novelty/discovery intent，预测用户对新内容的偏好变化 |
| [Loyola et al.](https://dl.acm.org/doi/10.1145/3109859.3109917) | RecSys 2017 | 显式 intent 建模 | 电商 browse vs purchase 二分 intent，encoder-decoder 架构 |
| [INSPIRE (Desai et al., Walmart)](https://arxiv.org/abs/2606.23889) | eCom@SIGIR 2026 | 电商广告检索 | **最近且最像我们的工作**，详见 1.2 |
| [MuISQA](https://arxiv.org/abs/2511.16283) | 2025 | Multi-intent RAG for QA | 不同场景（科学问答） |

### 1.1b 显式 intent 论文与 Intent-Q 的区别

上面 5 篇显式 intent 论文（Mehrotra, Bénédict, Shi, Kapoor, Loyola）有一个共同特点：都是**一次检测一种 intent**，然后用这个 intent 调节推荐策略。

| 维度 | 这 5 篇 | Intent-Q |
|------|---------|----------|
| Intent 数量 | 每个 session 检测**一种** active intent | 每个用户**同时**有 m 种 coexisting intents |
| Intent 作用 | 调节单一打分函数 / 切换算法 / 预测满意度 | 每个 intent 生成独立 query，驱动独立检索路径 |
| 检索路径 | 1 条 | m 条（per-intent） |
| 训练 | 分类器 / encoder-decoder / 无训练（问卷） | RL（GRPO，per-intent retrieval reward） |
| 任务 | 推荐（不做 query generation） | 检索（生成 text query → dense retriever） |

**核心区分：** 它们的 intent 是 session-level 状态（用户现在是在"逛"还是"买"？是想"发现新歌"还是"听老歌"？），检测后用来切换策略。我们的 intent 是用户在同一时刻并存的多种需求（Personalized + Complementary + Trending + Brand-loyalty），每种 intent 需要各自独立的检索路径才能被满足。

### 1.2 INSPIRE 详解

INSPIRE 是 Walmart 食品广告检索的 intent-aware 框架，核心思路是给 query 和 product 打上结构化属性标签再做匹配。

**流程：**
1. 定义 7 个属性维度：brand, flavor, dietary_preference, ingredient, product_subtype, cuisine_type, size
2. 用 3 个 teacher LLM（Gemma-3 27B, LLaMA-3.1 8B, Qwen3 8B）分别对 query 和 product 抽取属性值（JSON 输出），cross-model consensus 过滤噪声
3. GPT-4 做 verification（检查幻觉和遗漏）
4. LoRA SFT 蒸馏到 Phi-4-mini-instruct 做推理
5. 把预测的 intent 属性**拼接到 query text 里**送进 biencoder 做 dense retrieval

**跟我们的核心区别：**

| | INSPIRE | Intent-Q |
|---|---|---|
| "Intent" 含义 | 商品属性 facet（brand, flavor, dietary...） | 用户检索意图（Brand-seeking, Complementary, Exploratory...） |
| 粒度 | 一个 query 有多个属性，但**还是一次检索** | 每个 intent **各自独立检索** |
| 怎么用 intent | 属性值拼接到 query text 做 augmentation | 每个 intent 生成一条独立自然语言 query |
| 训练 | SFT 蒸馏 | RL（GRPO，检索结果做 reward） |
| 检索路径数 | 1 条 | m 条 |
| 解决的问题 | Query 太短/模糊，缺少隐式偏好 | 多 intent 几何稀释（Proposition 1） |

**定位：** INSPIRE 本质是 query expansion / augmentation。它用 intent 属性来丰富短 query 的语义，但不做 decomposition，不做 multi-path retrieval。我们在 related work 新增一段明确区分：INSPIRE 增强单条 query 表示，我们把请求分解为 per-intent 独立检索路径，解决的是不同层面的问题。

### 1.3 文献如何引出我们的 intent 概念

引用链条：
- **Jannach survey** → intent-aware rec 是已有研究方向，但所有方法都是用 intent 调节单一打分函数，不生成多条检索路径
- **MIND/ComiRec/MiaSRec** → 多 interest/intent 并存的建模在 ID-based 范式下已被广泛验证，但表示是 opaque latent vector，不能迁移
- **INSPIRE** → intent-aware 在文本检索中也开始被探索，但还是 single-query augmentation
- **我们 (Intent-Q)** → 把 "多 intent 并存 + 独立检索" 的结构从 ID-based 带到 text-based，同时用 RL 端到端训练 query generation，解决几何稀释

---

## 2. Updates on Abstract and Intro based on comments

### 2.1 反馈要点与应对

| 反馈 | 问题本质 | 修改方案 |
|------|----------|----------|
| Interpretability 无评测支撑 | "human-readable" "interpretable" 没有 user study，数字跟 gibberish query 一样 | **全文删除** interpretability 作为卖点的表述 |
| 真正的 differentiator 是 text-basedness | Text-based → 能迁移（Table 4 已证明），而 readable 没有评测 | Intro 和 related work 统一改为 "text-based formulation enables cross-catalog transfer" |

---

## 3. RQ 重构

### 3.1 RQ 变化

| | 旧 | 新 |
|---|---|---|
| RQ1 | 稀释瓶颈 (§4.1, §4.2) | **不变** |
| RQ2 | Interpretability (§4.1 qualitative examples) | **Label-free deployment** (§4.4)：per-intent 列表能否在不用 intent label 的情况下合并为可部署排序？ |
| RQ3 | Label-free deployment (§4.4) | **Structure vs multiplicity** (§5.2)：增益来自显式 intent 结构还是仅仅多几条检索路径？ |

### 3.2 为什么这样调

- **旧 RQ2 (Interpretability) 被删**：没有评测支撑，会被 reviewer 攻击。§5.1 的 qualitative analysis 保留为纯分析段落，不再承担回答 RQ 的责任。
- **Label-free 提前到 RQ2**：在论文结构中 §4.4 在 §5.2 之前，RQ 顺序跟章节顺序一致更流畅。
- **Structure vs multiplicity 作为 RQ3 收尾**：这是 central finding，放在最后做 punchline，读者印象最深。

### 3.3 新的叙事线

> RQ1（§4.1/4.2）证明稀释存在、分解有效 → RQ2（§4.4）证明部署时不需要 intent label → RQ3（§5.2）回答"为什么有效"：是 intent 结构而非路径数量

---

## 4. MQ-RL (MultiQuery-RL) 实验加入

### 4.1 MQ-RL 是什么

Compute-matched baseline：同一个 base model，同样的 GRPO 训练预算，生成 m 条 query，但 prompt 不带 intent label，只要求 "four different retrieval descriptions covering four different aspects"。Reward 是 fused-list NDCG。

### 4.2 改动

- Table 2 (Beauty)：加 MQ-RL 行 (0.0229)，Δ 行改为 "over MQ-RL" (+58%)
- Table 3 (MIND)：加 MQ-RL 行 (0.409)，新增 Δ 行 (+16%)
- §5.2：新增 "Compute-matched setting" 段落，介绍 MQ-RL 实验设计和结论
- Conclusion：更新 central finding 的证据链，加入 MQ-RL

### 4.3 意义

MQ-RL 补齐了 §5.2 "结构 vs 多路" 论证的最后一块：之前只有温度采样和 zero-shot 两种 control，都有 confound（一个复用单 query policy，一个没训练）。MQ-RL 去掉了两个 confound，是最强的 ablation。

---

## 5. Related Work 结构更新

新增两段 + 一处插入：

| 位置 | 内容 |
|------|------|
| Multi-interest 段（已有） | 插入 MiaSRec 引用，作为 session-based multi-intent 的代表 |
| **新段：Intent-aware retrieval** | 引 Jannach survey（方向已有）+ INSPIRE（单 query augmentation），跟我们做区分 |
| Multi-query decomposition 段（已有） | 不变 |

新段的核心论点：现有 intent-aware 方法要么用 intent 调节单一打分函数（survey 覆盖的所有方法），要么用 intent 属性增强单条 query（INSPIRE）。我们是第一个把 intent 分解为独立检索路径 + RL 端到端训练的。

---

## 6. Appendix A.4: Qualitative Case Studies

### 6.1 内容

在 Appendix A.4 新增了 qualitative case study 分析，每个数据集 4 个 case（一个 intent 一个），共 8 个 case。每个 case 展示 Intent-Q gold lane、MQ-RL best query、Single trained 的生成 query 文本和检索 rank，让 reviewer 直观看到三个 arm 的 query 质量差异。

### 6.2 Case 选取

| 数据集 | Intent | IQ Rank | MQ-RL Rank | Single Rank |
|--------|--------|---------|------------|-------------|
| Beauty | Personalized | 2 | 111 | 7,513 |
| Beauty | Complementary | 4 | 7,464 | 6,903 |
| Beauty | Trending | 4 | 36 | 518 |
| Beauty | Brand loyalty | 2 | 3,390 | 1,753 |
| MIND | Personalized | 1 | 4 | 69 |
| MIND | Trending | 1 | 17 | 60 |
| MIND | Zeitgeist | 1 | 18 | 42 |
| MIND | Exploratory | 2 | 25 | 22 |

所有 rank 已对照原始 JSONL 数据验证，完全一致。8 个 case 来自 8 个不同用户。

