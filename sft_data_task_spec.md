# 执行任务书：SFT 数据构造（MIND，warm-start 训练样本）

> **这份文档是给 Claude Code 的执行规格说明。** 配套阅读 `research_report_v6.md`（完整设计背景，尤其 §C H2 机制、§D.6 源构造、§D.7 评估）和 `proposal_en.md`（Proposed Approach / Training Plan）。
>
> **本任务的目的：** 为 SFT warm-start 构造训练样本。SFT 不是终点，是 bootstrap —— 让模型先看懂我们这套自创接口（多意图、PROFILE/SESSION/CONTEXT/INTENT 字段），把 RL 的起点 reward 从 ≈0 拉起来。真正的能力（尤其 H2 的"冲突信谁"）靠后续 RL 塑造，**不在这一步教**。
>
> **给 Claude Code 的总原则（务必遵守）：**
> 1. **一次只做一个 Step，做完停下来报告产出数字，等我确认后再做下一个。** 不要一口气做完。
> 2. 每个 Step 有明确「产出文件」和「验收标准」，做完打印验收数字。
> 3. 遇到设计判断分歧（阈值、字段含义、伪标签构造方式）**停下来问我**，不要自己拍板。
> 4. 脚本写成可独立运行的 `.py` 放 `src/`，产出放 `data/processed/`，不塞进 notebook。
> 5. 可复现：固定 seed=42，路径用 `config_sft.yaml` 管理，不 hardcode。

---

## 0. 背景（给 Claude Code 建 context）

推荐系统 RL 项目：训练 ≤2B 小模型，为多个并存意图各生成一条检索 query。**MIND（新闻）是主战场**，4 个意图源都全（Personalized / Exploratory / Trending / Zeitgeist），Week 1-2 已验证数据可挖（各源 4 万–13 万 target）。

**训练分两阶段：**
- **SFT warm-start（本任务造数据）** —— 教模型"看懂接口、每个源都能生成像样的 query"。
- **RL（GRPO，后续）** —— 用检索 recall 当 reward，塑造真正的能力，尤其 H2。

**为什么必须 SFT 不能跳过：** 我们的接口（[INTENT]=Zeitgeist、外部 CONTEXT、多源、多 query）是 Instruct 模型预训练里没有的，base 模型在 Exploratory/Zeitgeist 上起点 reward ≈ 0，RL 无法冷启动。SFT 先把模型推到"每个源都能偶尔命中"的状态，RL 才能接手。

**本任务只构造 SFT 训练样本，不训练模型、不跑 RL。**

---

## 1. 已定的设计决策（不要改，照做）

| 项 | 决定 |
|---|---|
| 数据集 | **MIND**（先做 MIND；Amazon 留后续） |
| 每源样本量 | **~10K/源**（4 源共 ~40K） |
| 教多少 | SFT 教 **H1 多源生成 + 会读 session 字段**；**不教 H2"冲突信谁"**（留给 RL） |
| 伪标签 query | 从每个源的 target **反向构造**，取**类目级共性**，过 recall 筛选；GPT-4o 仅兜底 |
| PROFILE | 原始历史（item title+category），**去掉 session**，不是总结的画像 |
| SESSION | 最后 ≤3 次点击 ∩ 最近时间窗；可空 |
| 生成方式 | 每个意图一条 query（per-source 独立，SFT 阶段不做联合 autoregressive） |

> **关于 session 的关键边界（务必理解）：** SFT 阶段，session 字段要出现在输入里、模型要学会"读它并把近期兴趣纳入生成"。但 **SFT 的伪标签绝不体现"冲突时该偏向 session 还是 profile"那个决策** —— 那是 H2，没有标准答案，只能靠 RL 的 recall reward 学。SFT 这里的 session 只是"让模型熟悉这个字段、会用它"，是热身，不是教 H2。

---

## 2. 伪标签 query 怎么构造（核心，最容易出错）

我们没有"标准答案 query"（用户只留了 click，没留 query）。所以从 target **反向构造**。

### 2.1 基本方法：类目级共性反构造

对某个源的一组 target item：
1. 取这些 target 的 **category**（MIND 新闻有 category/subcategory，如 `sports`、`politics`、`finance-realestate`）。
2. 抽**类目级共性**，构造一条自然语言 query，描述"这类内容"。
   - 例：target = {一篇弹劾听证报道, 一篇参议院调查报道} → 共性 = politics/investigation → query = `"in-depth political news and investigations"`
3. **绝对禁止**：直接抄 target 的标题/实体作为 query（那等于背答案，RL 阶段会 reward-hack）。query 必须是**类目级、泛化的**，不含具体 target 标题里的专有名词。

### 2.2 各源的构造侧重（读不同字段）

- **Personalized** —— query 反映 PROFILE 的主导类目（用户一贯偏好）。
- **Exploratory** —— query 指向**历史之外**的新类目（target 落在 profile 没出现过的 category）。
- **Trending** —— query 用 **CONTEXT**（当周/当时段全局热门类目），不是从 profile 推。
- **Zeitgeist** —— query 用 **CONTEXT**（当时的真实事件 burst，Week 1-2 已能检测，如 Santa Clarita 枪击、弹劾听证）。

### 2.3 质量过滤

- 构造出 query 后，用**冻结的 retriever（BGE-base-en-v1.5）**检索，检查这条 query 能不能召回该源的 target（recall）。
- **只保留 recall 达标的样本**（阈值待定，先用"该 query 能在候选池 top-K 里召回 ≥1 个该源 target"作初筛，K 待定）。
- recall 不达标的 query 丢弃或重构。

### 2.4 GPT-4o 兜底（仅当 2.1 不够）

- 若某源（尤其 Zeitgeist）类目级反构造的 query 质量差/数量不够，**才**用 GPT-4o 看 target 生成 query。
- ⚠️ GPT-4o 是兜底不是主力：Rec-R1 证明"SFT 上限 = 生成标签的模型"，我们要 RL 突破 GPT-4o，所以 SFT 标签尽量别全靠 GPT-4o。

---

## 3. 训练样本格式

每条 SFT 样本 = `(prompt 输入, target query 输出)`。

**prompt 输入**（4 字段）：
```
[PROFILE]  {用户长期历史的 item title+category 列表，去掉 session}
[SESSION]  {最后 ≤3 次点击 ∩ 最近窗口；可空，空时显式标 "none"}
[CONTEXT]  {该时段的全局热门类目 / 事件 burst；Personalized/Exploratory 可为空}
[INTENT]   {Personalized | Exploratory | Trending | Zeitgeist 之一}
```

**target 输出**：一条自然语言检索 query（类目级，2.1 构造的）。

> 同一个用户在同一时刻，可以为不同 INTENT 各生成一条样本（4 个源 → 最多 4 条样本），但每条样本只服务一个 INTENT。

---

## 4. Steps（一次一个，做完停下报数）

### Step 1 — 复用 Week 1-2 的源 target，确认四源 target 在手
- 读 Week 1-2 已产出的四源 target（Personalized/Exploratory/Trending/Zeitgeist 各 4万–13万）。
- **产出**：确认四源 target 数量、每个 target 的 (user, item, category, timestamp) 齐全。
- **验收**：打印四源 target 数、category 字段非空率、CONTEXT（热门类目/事件）可取的时段覆盖。

### Step 2 — 构造 PROFILE / SESSION / CONTEXT 字段
- 对每个 target，切出 PROFILE（历史去 session）、SESSION（最后≤3∩窗口）、CONTEXT（该时段热门/事件）。
- **产出**：`data/processed/sft_inputs.parquet`（每行一个候选样本的四字段）。
- **验收**：打印 PROFILE 长度分布、SESSION 非空率、CONTEXT 非空率（分源）。

### Step 2b — 构造 cold-start / session-shift 样本（H2 热身，关键）
> **原则（务必理解）：只造"情况"，不编码"信谁"。** 我们要让 SFT 集里有足够的冲突/冷启动场景，否则全是 ~80% 延续型样本，模型从没见过冲突。但伪标签 query 仍只按"该 query 检索什么内容"（即 target 的类目）构造，**绝不加任何 `<trust:...>` 标记、也不写死"shift 就信 session"的规则**。模型从数据分布里自己统计出规律；真正"冲突时精准降权 profile"的决策留给 RL。

构造两类样本（在 Step 2 的输入基础上派生）：
- **cold-start**：把 PROFILE 截断到很短（如首 1-3 次点击）或置空，SESSION 用之后的点击，target 用更后面的点击。伪标签 query 按 target 类目构造——profile 空时 query 自然只能贴 session，这是情况逼出来的，不是标注的。
  - 自然 cold-start 用户仅 ~2%，所以靠**截断历史**合成。
- **session-shift**：筛选 PROFILE 主导类目 ≠ SESSION 类目的样本（用户口味切换）。伪标签 query 按 target 真实类目构造（target 跟着 session 走时，query 自然贴 session）。
- **占比目标**：保证 cold-start + session-shift 在最终 SFT 集里有**足够占比**（具体比例停下来问我；至少不能被延续型淹没）。
- **产出**：`data/processed/sft_conflict_samples.parquet`（标注每条属 cold-start / shift / 延续型，供后续分桶用）。
- **验收**：打印三类样本数与占比；各打印 10 条样例，**人工确认伪标签里没有任何"信谁"的显式信号**（没有 trust 标记、query 只是类目级内容）。

### Step 3 — 反向构造伪标签 query（类目级，2.1）
- 按 2.1/2.2 为每源构造 query。**先做 Personalized + Exploratory（最直接），停下来给我看 20 条样例**，确认质量和"不抄标题"后再做 Trending/Zeitgeist。
- **产出**：`data/processed/sft_pseudo_queries.parquet`（样本 + 构造的 query）。
- **验收**：每源打印 10-20 条 (输入摘要 → query) 样例，人工查"是否类目级、是否泄露 target 标题"。

### Step 4 — recall 质量过滤（2.3）
- 用冻结 BGE 检索，过滤掉 recall 不达标的样本。
- **产出**：`data/processed/sft_filtered.parquet`。
- **验收**：打印过滤前后每源样本数、过滤率、达标样本的 recall 分布。

### Step 5 — 采样到 ~10K/源 + 组装最终 SFT 集
- 每源采样到 ~10K（不足则全留 + 报告缺口；Zeitgeist 可能不足，停下报我）。
- 采样时**保留 Step 2b 的 cold-start / session-shift 占比目标**（别让随机采样把冲突样本稀释掉）。
- 组装成最终 `(prompt, query)` 训练格式。
- **产出**：`data/processed/sft_train.jsonl`（最终 SFT 训练集）+ `config_sft.yaml`。
- **验收**：打印最终各源样本数、prompt 长度分布、cold-start/shift/延续型三类占比、一条完整样本的 full text。

---

## 5. 产出清单

| 文件 | 内容 |
|---|---|
| `src/build_sft_inputs.py` | Step 2 字段构造 |
| `src/build_conflict_samples.py` | Step 2b cold-start / session-shift 构造 |
| `src/build_pseudo_queries.py` | Step 3 反向构造 query |
| `src/filter_by_recall.py` | Step 4 recall 过滤 |
| `src/assemble_sft.py` | Step 5 采样 + 组装 |
| `data/processed/sft_train.jsonl` | **最终 SFT 训练集** |
| `config_sft.yaml` | 路径、阈值、seed |

---

## 6. 停下来问我的点（不要自己拍板）

1. **recall 过滤的阈值和候选池 K** —— 多严？候选池多大？
2. **Zeitgeist 样本不足 10K 时** —— 降量？还是放宽事件 burst 阈值？
3. **类目级 query 的"粒度"** —— category 还是 subcategory 级？（太粗没区分度，太细像抄答案）
4. **GPT-4o 兜底要不要启用** —— 哪个源、占比上限多少？
5. **PROFILE 长度上限** —— 截断到多少 item？
6. **cold-start / session-shift 占比** —— 这两类在最终 SFT 集里各占多少？（保证够多让模型见到冲突，但别失真到不像真实分布）
7. **cold-start 截断点** —— PROFILE 截到首几次点击（1？2？3？）算 cold-start？
