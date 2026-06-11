# 执行任务书：Amazon Beauty 副战场验证（探查 + 源构造，重点验 Trending）

> **这份文档是给 Claude Code 的执行规格说明。** 配套阅读 `research_report_v5.md`（完整设计背景，尤其 §D.4/D.5 数据集与源构造、§D.7 评估）。
>
> **本任务的目的不是"处理完数据"，而是回答三个 GO/NO-GO 问题：**
> 1. Amazon Beauty 符合我们的 setting 吗（有 user/item/timestamp/category，够构造源）？
> 2. 三个源（Personalized / Exploratory / Trending）各能挖出多少，够训练吗？
> 3. **Trending 在电商上到底行不行？**（这是最大风险点，电商流行周期长、信号弱，重点验证）
>
> **给 Claude Code 的总原则（务必遵守）：**
> 1. **一次只做一个 Step，做完停下来报告产出数字，等我确认后再做下一个。** 不要一口气做完。
> 2. 每个 Step 有明确「产出文件」和「验收标准」，做完打印验收数字。
> 3. 遇到设计判断分歧（阈值、字段含义、窗口选择）**停下来问我**，不要自己拍板。Trending 尤其如此。
> 4. 脚本写成可独立运行的 `.py` 放 `src/`，产出放 `data/processed/`，不要塞进 notebook。
> 5. 可复现：固定 seed=42，路径用 `config.yaml` 管理，不 hardcode。

---

## 0. 项目背景（30 秒，给 Claude Code 建 context）

我们做一个推荐系统 RL 项目：训练小模型，为多个并存意图各生成一条检索 query。**MIND（新闻）是主战场，已验证完成；Amazon Beauty（电商）是副战场**，作用是：(a) 对齐领域标准数据集（GPT4Rec/GLoSS/Rec-R1 都用 Amazon），(b) 证明"换个领域、换套源，方法依然成立"。

**电商场景的源实例化**（和新闻不同）：
- **Personalized** —— 复购/延续：买的东西落在历史偏好品类内
- **Exploratory** —— 跨品类：买了历史没碰过的新品类
- **Trending** —— 当下热销：买的东西在购买时刻属于近期热门
- ⚠️ **没有 Zeitgeist**（电商无"现实世界事件"对应物，本任务不构造）

**本任务不训练任何模型、不生成 query**，只做数据探查 + 源构造 + 可行性判断。

---

## 1. 数据准备（Step 0，先确认再动手）

### 1.1 数据集
**Amazon Reviews 2023**，**Beauty and Personal Care** 子集，用 **5-core** 版本（过滤掉交互数 < 5 的 user 和 item —— 这是 GPT4Rec/GLoSS/Rec-R1 的领域标准，数据更干净）。

来源：HuggingFace `McAuley-Lab/Amazon-Reviews-2023`。两类文件都要：
- **review 文件**（用户交互）：含 user_id, item_id (parent_asin), rating, timestamp, ...
- **item metadata 文件**：含 parent_asin, title, categories, store/brand, price, ...

### 1.2 ⚠️ 已知的坑（提前避免）
- **版本固定**：有用户反馈新版 `datasets` 库加载 Amazon-Reviews-2023 会报 `DatasetGenerationError`。**先固定 `datasets==2.17.0`，Python 3.9+**；若仍报错，停下来告诉我，不要乱升级。
- **用 5-core 不要 raw**：raw 全量 17M+ reviews、几个 GB，加载痛苦且没必要。优先找官方提供的 5-core / benchmark split。
- **timestamp 精度未知**：可能是秒级或毫秒级 unix 时间戳。**Step 1 必须先确认精度**（Trending 窗口依赖它）。
- **category 是层级列表**：`categories` 字段通常是一个 list（粗→细），如 `["Beauty", "Makeup", "Lips", "Lipstick"]`。**Step 1 要确认有几级、最细一级长什么样**。

**第一件事**：检查 `./data/amazon_beauty/` 是否已有数据。没有就用 HuggingFace `load_dataset` 下载并缓存到本地。下载成功后**先停下来报告下载了什么**，再进 Step 1。

---

## 2. Step 1 — 纯探查（先回答"符合 setting 吗"）

### 目标
**只加载和统计，不构造任何源。** 先看清楚数据长什么样，判断它能不能支撑我们的 setting。

### 要做的事
1. 写 `src/load_amazon.py`：加载 review 和 metadata，解析成结构化 DataFrame。
2. 按 user 把交互按 timestamp 排序，形成每个用户的**购买序列**。
3. 打印数据概况（验收用）。

### 产出
- `src/load_amazon.py`
- `data/processed/interactions.parquet`（user_id, item_id, rating, timestamp，按时间排序）
- `data/processed/item_meta.parquet`（item_id, title, categories 各级, brand, price）
- 一份打印到 stdout 的概况报告

### 验收标准（打印这些，这一步就能判断"符合 setting 吗"）
1. **规模**：唯一 user 数、唯一 item 数、总交互数。
2. **timestamp**：精度（秒/毫秒？打印几个原始值）、最早和最晚时间、**总时间跨度（多少年/月）**。
3. **序列长度**：每用户平均交互数、中位数、分布（这决定 leave-one-out 够不够）。
4. **category 层级**：`categories` 字段有几级？打印 10 个样例。**最细一级有多少个不同取值**？各级的 category 数量分布。
5. **每用户历史覆盖几个 category**：平均、中位数（这决定 Exploratory 有没有信号 —— 如果大家都只买一个 category，就没"跨品类"可言）。
6. **数据稀疏度**：交互按时间的分布（是否集中在某几年？早期是否太稀疏？）。

### ⚠️ 停下来报告
打印完以上，**停下来等我看**。我要根据这些判断：
- timestamp 精度够不够做 Trending 窗口
- category 层级够不够细做 Exploratory
- 时间跨度/密度够不够做 Trending（如果总共才几个月、或交互极稀疏，Trending 可能根本没信号）

**不要自己进 Step 2。**

---

## 3. Step 2 — 构造 Personalized / Exploratory（先做容易的两个）

> 这两个源在电商上信号清晰、好构造，先做。Trending 单独放 Step 3 重点处理。

### 用 leave-one-out 定义 target
对每个用户的购买序列，**留出最后一个购买 item 作为 target**（倒数第二个作 validation，其余作 history）。对这个 target item，判断它属于哪些源。

### 源定义（用 Step 1 确认的最细 category 粒度）
设 `hist_cats` = 用户 history 里所有 item 的 category 集合（用最细一级），`top_cats` = 频次 top-K 的 category。

| 源 | 判定 target item `c` |
|---|---|
| **Personalized** | `c` 的最细 category ∈ 用户 `top_cats`（落在历史偏好内） |
| **Exploratory** | `c` 的最细 category ∉ `hist_cats`（历史从没买过的新品类）|

- **Exploratory 放宽备选**：若 binary 定义信号太少，用连续 novelty —— `novelty(c) = 1 − (该 category 在 history 的占比)`，target = novelty ≥ 0.5 的购买。**先按 binary 做，报告数量，若太少再问我要不要放宽。**

### 产出
- `src/build_sources_pe.py`
- `data/processed/targets_pe.parquet`（user_id, target_item, is_personalized, is_exploratory, novelty_score）
- 统计报告

### 验收标准
1. **Personalized / Exploratory 各有多少 target 实例**（绝对数）。
2. **各占总用户的比例**（覆盖率）。
3. 两者**重叠情况**。
4. Exploratory 若用 binary 太少（比如 < 总数 5%），报告连续 novelty 放宽后的数量，等我定。

---

## 4. Step 3 — 构造 Trending（★最大风险点，三种窗口都试★）

> **这是整个任务的核心。** 电商 Trending 信号弱（流行周期长、与 Personalized 重叠多），所以**不要只试一种定义，三种都试、报数据，让我看哪种有信号**。不要自己选一种就定。

### 通用逻辑
对每个 target（购买事件，在时刻 t），判断该 item 是否在 **t 之前的某个时间窗口内**属于"近期热销"。
- **⚠️ 严格无未来泄露**：窗口统计只用 t 之前的购买，绝不用 t 之后。按时间正序处理。

### 三种方案都实现并报数据
| 方案 | 窗口 | "热销"定义 |
|---|---|---|
| **T-A** | 前 7 天 | item 在 `[t-7d, t)` 的购买次数 ≥ 该窗口购买分布的 95 分位 |
| **T-B** | 前 30 天 | item 在 `[t-30d, t)` 的购买次数 ≥ 95 分位 |
| **T-C** | 累积流行度 | 用 metadata 的 `rating_number`（累积评论数）top-X% —— 注意这是**累积非当下**，作对照看差异 |

### 产出
- `src/build_trending.py`（与 PE 共享统计工具，抽到 `src/stats_utils.py`）
- `data/processed/targets_trending.parquet`（user_id, target_item, is_trending_A, is_trending_B, is_trending_C）
- **Trending 可行性报告**（验收核心）

### 验收标准（★这一步决定 Trending 在电商上行不行★）
1. **三种方案各挖出多少 Trending target**（绝对数 + 覆盖率），并排对比。
2. **Trending 与 Personalized 的重叠率**（每种方案）—— ⚠️ **关键**：如果 Trending target 绝大多数也是 Personalized（热销品=大众口味），说明 Trending 在电商上**和 Personalized 无法区分**，这是个坏信号，要如实报告。
3. **窗口内购买分布**：`[t-7d,t)` 和 `[t-30d,t)` 平均每窗口有多少购买？如果太稀疏（很多窗口购买数为个位数），95 分位没意义 —— 报告这个情况。
4. **face validity 抽查**：打印几个被判为 Trending 的 item 的 title + 购买时间，人工看是否合理（是不是真的当时在热销）。

### ⚠️ Trending 的 GO/NO-GO 判断（报告结论，不要自己拍板）
报告以下结论给我，由我决定：
- 三种方案里**哪种有可用信号**（数量够 + 与 Personalized 区分度够）？
- 如果三种都不行（要么数量太少，要么全和 Personalized 重叠）→ **如实说"电商 Trending 信号不足"**，我们会考虑：弱化 Trending 为次要源 / 只在 MIND 验证 Trending / 改用别的定义。**这是预期内的风险，不达标是有用的信息，不要硬凑。**

---

## 5. Step 4 — 汇总可行性报告

### 目标
把三个源的结果汇总成一份给我做决策的报告。

### 产出
- `reports/amazon_feasibility.md`，包含：
  1. **setting 符合度**：user/item/timestamp/category 概况（来自 Step 1）
  2. **三个源的数量表**：
     ```
     源              target 实例   覆盖率   与 Personalized 重叠
     Personalized    ?            ?        —
     Exploratory     ?            ?        ?
     Trending (最佳方案)  ?        ?        ?
     ```
  3. **每源是否达到训练所需量级**（参考：每源 ≥ 5K target 比较安全，和 MIND 的量级对比）
  4. **Trending 三方案对比 + 推荐**
  5. **GO/NO-GO 结论**：Amazon Beauty 能支撑几个源？2.5 个（P/E 强、T 弱）还是 3 个？

---

## 6. 执行 checklist（给 Claude Code）

```
[ ] Step 0  下载 Amazon Beauty 5-core（固定 datasets==2.17.0）→ 报告下载内容 → 等我确认
[ ] Step 1  纯探查 → 打印数据概况（尤其 timestamp 精度、category 层级、时间跨度）→ ★等我判断符合 setting 吗★
[ ] Step 2  构造 Personalized / Exploratory → 报数量 → 等我确认
[ ] Step 3  构造 Trending 三方案 → ★报三方案对比 + 与 Personalized 重叠 → 等我定 Trending 行不行★
[ ] Step 4  汇总 feasibility 报告 → GO/NO-GO 结论
```

**再次强调：每步做完停下报数字。Trending（Step 3）三种方案都要试，不要自己选一种。任何源数量不达标或 Trending 和 Personalized 无法区分，如实报告 + 给方案，不要硬凑定义。**

---

## 7. 明确「不做」的事（防跑偏）
- ❌ 不训练任何模型、不生成 query、不调 LLM
- ❌ 不构造 Zeitgeist（电商无对应物）
- ❌ 不做检索/baseline（这是后续，本任务只到"源能不能构造出来"）
- ❌ 不用 raw 全量（用 5-core）
- ❌ Trending 不要自己选一种定义就定（三种都试、报数据）
- ❌ category 粒度、Exploratory 放宽、Trending 窗口选择 —— 有疑问停下来问，不自己拍板
