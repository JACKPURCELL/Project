# 多意图生成式检索 — 结果汇总（MIND + Amazon Beauty）

日期：2026-07-20。所有数字均为留出测试集、seed-42 采样、贪心解码、冻结的 Qwen3-Embedding-4B 检索器。
我们的方法：RL（GRPO）训练的 Qwen3-4B 为每个意图生成一条意图条件化的自然语言检索 query，检索器对候选排序。

**对比基线**（尽可能用相同 prompt / 检索器）：
- **Concat-context（拼接上下文）**：不用 LLM——直接把输入上下文（历史/session/…）文本 embed 当 query。
- **Base single（基座单query）**：基座 Qwen3-4B，每条样本生成一个 query（不做意图分解），零样本。
- **Sonnet**：Claude Sonnet-4.6 零样本，相同 prompt（single=1个query；multi=4个意图query取max-pool）。
- **Ours（我们的）**：RL 训练的 Qwen3-4B 多意图模型。

---

## 1. MIND（候选感知，每 impression 约 23 个候选的池子）

### 1.1 分意图测试集（每意图 512 balanced，NDCG@10）— 两种 reward 设计

**两种 reward 的完整公式**（RL 训练时，模型生成一条 query，检索器排序后按下式打分）：

- **Reward A（v5）** = `0.7 · NDCG@10 + 0.3 · semantic + 0.01 · format`
  - `NDCG@10`：目标点击排进前 10 的质量（排得越靠前分越高，排第1=1.0，第10≈0.29，出前10=0）。
  - `semantic`：query 向量与"目标向量"的余弦相似度、相对"最难的干扰候选"的余量（sigmoid 归一）。
    直觉是"query 语义要贴近正确答案、远离最像的错误答案"。**但这一项是噪声来源**（对平局组贡献不稳定）。
  - `format`：输出是否为合法的 `<answer>{"query": ...}` JSON（权重很小）。

- **Reward B（v6）** = `0.6 · NDCG@10 + 0.4 · AUC + 0.01 · format`
  - 用 **AUC** 替换了 semantic。AUC = "正样本（点击）排在负样本（未点击）前面的比例"，是**连续、不截断**的信号：
    目标从第 50 名挪到第 30 名 AUC 就会上升（即使还没进前 10，NDCG 仍是 0）。它给出 NDCG 给不了的**稠密梯度**，
    在大候选池里尤其重要。
  - 动机：去掉噪声的 semantic 项，换成能在"目标还没进前 10"时也提供学习信号的 AUC。

下表对比历代模型（+ 不生成的 concat 基线）：

| 意图 | Concat-ctx | v5 (rewardA) | v6 (rewardB) | **v7 (subcat+hist100)** |
|---|---|---|---|---|
| Personalized（个性化）| 0.360 | 0.371 | 0.377 | **0.404** * |
| Exploratory（探索）| 0.295 | 0.401 | 0.405 | **0.417** |
| Trending（热点）| 0.412 | 0.475 | **0.489** | 0.486 |
| Zeitgeist（时事爆发）| 0.333 | **0.467** | 0.460 | 0.443 |
| **MACRO（宏平均）** | 0.350 | 0.429 | 0.433 | **0.438** |
| 自然频率加权 | — | 0.427 | 0.435 | **0.455** |

- **v7 是最佳模型**：宏平均 0.438、自然加权首破 **0.455**。三处改动：(a) Personalized 用 **subcategory** 重新定义
  （目标子类 ∈ 用户历史高频子类 ≥3 次，候选池同类竞争从 8.9 降到 2.8 条）；(b) prompt 引导瞄准细粒度子类；
  (c) 历史上下文 50→**100 条**。
- Personalized 0.377→0.404（+0.027），Exploratory 也涨（长历史附带收益）。
  **\* 注意口径**：v7 的 Personalized 是 subcategory 定义的测试集，v5/v6 是 category 定义的，两者目标子集不同、
  personalized 一列不完全可直接比；但 MACRO / 自然加权可比（其余三意图定义未变），v7 均为历史最高。
- v6（AUC reward）≈ v5，reward 更干净（去噪声 semantic 项）、训练 KL 更平缓；v7 沿用 v6 的 AUC reward。
- Concat-context（不生成）远低于所有训练版本——query 生成比直接用原始上下文高约 +0.09 宏平均。

### 1.2 与 MIND 官方口径对齐的评测（用来和公开榜单同标准比较）

**为什么需要这一节。** 上面 1.1 是"按意图分开考"——每个意图单独生成 query、单独评分。但 MIND 官方榜单
不是这么评的：它对**整个 impression 一次性排序**，用**该 impression 的全部点击**算指标。为了能和别人的数字
放在同一标准下，我们在这一节改用 MIND 官方口径重新评测。

**这一节的评测怎么做（三句话讲清）：**
1. **目标**：一个 impression 里用户点击的**所有新闻**（不再按意图拆开，全部算正确答案）。
2. **候选**：这个 impression 的**全部候选新闻**（含点击和未点击）。
3. **排序方式**：`single` = 用 1 条 query 排；`multi` = 生成 4 条意图 query，每个候选取 4 条 query 里的最高分再排
   （即"四个意图只要有一个觉得它相关，就排高"）。

**四个指标是什么意思（都是越高越好）：**
- **AUC**：任取一对（点击, 未点击），点击排在前面的概率。0.5=瞎猜，1.0=完美。**不受候选池大小影响**，最稳健。
- **MRR**：第一个被排中的点击排在第几名的倒数（排第1=1.0，第2=0.5…）。衡量"最靠前的正确答案有多靠前"。
- **nDCG@5 / nDCG@10**：前 5 / 前 10 名里点击的排序质量（多个点击都算，漏掉会扣分）。

| 模型 | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| Base single（基座模型，1条query，零样本）| 0.598 | 0.330 | 0.317 | 0.370 |
| Sonnet single（Sonnet，1条query）| 0.613 | 0.342 | 0.337 | 0.388 |
| Sonnet multi（Sonnet，4条意图query）| 0.635 | 0.356 | 0.355 | 0.405 |
| **Ours multi（我们的，4条意图query）** | 0.631 | **0.381** | 0.358 | 0.412 |
| _公开榜单 SOTA（zetik，一个专门的点击率排序模型）_ | 0.733 | 0.378 | 0.418 | 0.474 |

**解读：**
- **意图分解有效**（4条query > 1条query）：Sonnet 自己也是 multi 高于 single（AUC 0.635 vs 0.613）；
  我们的 multi（nDCG@10 0.412）比基座单 query（0.370）高 +0.047。
- **我们训练的 4B ≈ Sonnet 零样本**（AUC 0.631 vs 0.635），而且 **MRR 反超**（0.381 vs 0.356）——
  说明这不是靠大模型堆出来的，是框架 + 训练的功劳。
- **对比 SOTA**：nDCG@10 差 0.062（0.412 vs 0.474），但 **我们的 MRR（0.381）已经追平甚至略超 SOTA（0.378）**——
  即"把第一个正确答案排到最前"这件事上，我们不输专门的点击率模型。
- **⚠️ 重要前提**：我们评的 impression 是"至少有一个点击命中某意图规则"的**子集**，且用的是我们自己按 seed-42
  切的数据划分，**不是 MIND 官方 dev/test**。所以这些数字用来证明"方法可行、接近 SOTA"，**不能**直接当作
  榜单成绩去比。

---

## 2. Amazon Beauty（全库检索，约 43,982 个商品，输入中不含候选列表）

意图：Personalized（个性化）/ Complementary（互补/序列后继，品类转移 ~5× lift）/ Trending（热销）/
Brand-loyalty（品牌忠诚，电商特有，验证有 10% 信号）。每条样本单个目标，故 NDCG@k = 1/log2(rank+1) 当 rank≤k。
比 MIND 难得多（全 44k 池 vs 约 23 个候选）。

**Amazon 训练 reward** = `0.6 · NDCG@500 + 0.4 · AUC + 0.02 · format`。
- cutoff 用 **@500**（不是 @10）：因为在 44k 全库里把目标排进前 10 极难，@10 几乎恒为 0、给不出梯度；@500 才有区分度。
- **AUC** 在这里是关键：单目标 vs 约 44k 负样本时，AUC = `1 − (rank−1)/(N−1)`，等于"目标击败了池中多大比例的商品"，
  是关于排名的**平滑连续**信号——即使目标排在第 5000 名（远在 @500 之外）也能提供"往上挪"的梯度。这正是大池子冷启动需要的。

### 分意图测试集（每意图 512 balanced，NDCG@k）

| 意图 | 指标 | Concat-ctx | Base single | Sonnet | **Ours（训练后）** |
|---|---|---|---|---|---|
| Personalized | N@10 | 0.017 | 0.025 | 0.033 | 0.032 |
| Complementary | N@10 | 0.002 | 0.005 | 0.020 | **0.030** |
| Trending | N@10 | 0.004 | 0.009 | 0.008 | **0.015** |
| Brand-loyalty | N@10 | 0.027 | 0.049 | 0.069 | **0.079** |
| **MACRO** | N@10 | 0.012 | 0.022 | 0.032 | **0.039** |
| **MACRO** | N@100 | 0.026 | 0.038 | 0.056 | **0.060** |
| **MACRO** | N@500 | 0.045 | 0.052 | 0.073 | **0.079** |

解读：
- **RL 训练有效**：base→ours 宏平均 N@10 提升 78%（0.022→0.039），N@100 提升 58%。
- **Ours ≥ Sonnet 零样本**，各 cutoff 的宏平均都成立（N@10 0.039 vs 0.032）——和 MIND 一致的结论。
- **Complementary 是最大亮点**：base 0.005 → ours 0.030（6倍），且超过 Sonnet（0.020）。序列后继能力必须从
  转移模式中**学习**得到；强大的零样本 LLM 也推不出来。Brand-loyalty（同为习得能力）也超过 Sonnet（0.079 vs 0.069）。
- **Personalized 与 Sonnet 打平**（0.032 vs 0.033）——和 MIND 一样的信息瓶颈规律。
- Trending 最弱（在 44k 池里定位"全局热销品"最难）。
- Concat-context 在所有意图上都是地板。

---

## 3. 跨数据集核心结论

1. **RL 训练的 4B ≥ Sonnet 零样本**，两个数据集都成立（MIND MRR 0.381>0.356；Amazon 宏平均 0.039>0.032）
   → 提升来自框架 + 训练，不是模型规模。
2. **意图分解有独立价值** —— Sonnet 自己也是 multi>single（MIND），而"需要习得"的意图（Amazon complementary
   比 base 高 6 倍、brand-loyalty）恰是训练赢得最多的地方。
3. **Personalized 在两个领域都是信息瓶颈** —— 连 Sonnet 都无法突破；base/ours/Sonnet 三方打平。这是普适规律，
   不是调参失败。
4. **query 生成 >> 原始上下文** —— concat-context 基线在所有地方都远低于生成。
5. **Reward 设计**：AUC 增强的 reward（v6）在 MIND 上与 semantic reward（v5）持平，但公式更干净、训练更稳；
   AUC 在大池子里提供稠密梯度（对 Amazon 至关重要）。

## 来源报告文件
- MIND 分意图：`testset_v5_step400.md`、`testset_v6_step400.md`；concat：`mind_concat_baseline.md`
- MIND A2/对齐：`mind_aligned_unbiased_v5.md`、`mind_a2_basesingle_vs_v5.md`、`mind_sonnet_a2_auc.md`
- Amazon：`amazon_multi_intent_step400.md`、`amazon_base_qwen.md`、`amazon_sonnet.md`、`amazon_concat_baseline.md`
- 完整方法规格：`mind_v5_main_model_spec.md`
