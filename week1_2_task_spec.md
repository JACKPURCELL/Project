# Week 1-2 执行任务书：MIND-small 数据 Pipeline + 4-Source Target + Context + Baselines

> **这份文档是给 Claude Code 的执行规格说明。** 配套阅读 `research_report_v3.md`（完整设计背景）。本文档只覆盖**第 1-2 周**：数据处理 + baseline，**不涉及任何模型训练、不生成我们自己的 query**。
>
> **给 Claude Code 的总原则（务必遵守）**：
> 1. **一次只做一个 Step，做完停下来报告产出，等我确认后再做下一个。** 不要一口气把 4 个 Step 全做完。
> 2. 每个 Step 都有明确的「产出文件」和「验收标准」。做完后打印验收所需的统计数字。
> 3. 遇到设计上的判断分歧（如某个阈值、某个字段含义不确定），**停下来问我**，不要自己拍板。
> 4. 所有脚本写成可独立运行的 `.py`，放在 `src/`，产出放在 `data/processed/`，不要把逻辑塞进 notebook。
> 5. 代码要可复现：固定随机种子（seed=42），所有路径用配置文件 `config.yaml` 管理，不要 hardcode。

---

## 0. 项目背景（30 秒版，给 Claude Code 建立 context）

我们在做一个推荐系统的 RL 项目：训练一个小模型，为「内容发现」的 4 个意图源各生成一条检索 query。4 个源是：
- **Trending**（当前大众在点什么）
- **Personalized**（用户一贯口味）
- **Exploratory**（用户没接触过的新领域）
- **Zeitgeist**（当前现实世界正在发生的事件）

**第 1-2 周的目标**：在 MIND-small 数据集上，把「原始 log → 能算 reward 的训练样本」这条数据管线跑通，并验证数据量是否足够支撑后续训练。**这一阶段不训练任何模型。**

---

## 1. 环境与数据准备（Step 0，做这个之前先确认）

### 1.1 数据集
**MIND-small**（Microsoft News Dataset，small 版，~50K users）。官方下载：`https://msnews.github.io/`

需要的文件（train 和 dev 两个 split 各有一份）：
- `behaviors.tsv` — impression logs
- `news.tsv` — 新闻 metadata
- `entity_embedding.vec` — Wikipedia entity 的 100-dim embedding（本阶段可选，先不用）

**⚠️ 第一件事**：检查 `./data/` 下是否已有这些文件。如果没有，**告诉我，让我手动下载**（MIND 需要同意 license，不要自动爬）。不要假设数据存在。

### 1.2 数据字段说明（重要，避免解析错误）

**`behaviors.tsv`**（5 列，tab 分隔，无表头）：
| 列 | 名称 | 说明 |
|---|---|---|
| 1 | Impression ID | 整数，本次曝光的唯一 ID |
| 2 | User ID | 如 `U13740` |
| 3 | Time | 格式 `MM/DD/YYYY HH:MM:SS AM/PM`，如 `11/11/2019 9:05:58 AM` |
| 4 | History | 该用户**历史点击**的 news ID，空格分隔，按时间排序（如 `N55189 N42782 N34694`）。**可能为空**（cold-start 用户） |
| 5 | Impressions | 本次曝光列表，空格分隔，每项格式 `NewsID-Label`，`Label=1` 表示点击，`0` 表示未点击（如 `N20486-0 N55689-1 N3826-0`） |

**`news.tsv`**（7 列，tab 分隔，无表头）：
| 列 | 名称 | 说明 |
|---|---|---|
| 1 | News ID | 如 `N55189` |
| 2 | Category | 一级类目，如 `lifestyle`、`news`、`sports`（约 17 个） |
| 3 | SubCategory | 二级类目，如 `weightloss` |
| 4 | Title | 标题文本 |
| 5 | Abstract | 摘要文本（**可能为空**） |
| 6 | URL | 新闻链接 |
| 7 | Title Entities | JSON 数组，每项含 `WikidataId`、`Label`、`Type` 等（**可能为空 `[]`**） |
| 8 | Abstract Entities | 同上，针对摘要（**可能为空**） |

> 注意：news.tsv 实际是 7 个 tab 分隔字段但 entity 占两列，解析时按 8 列处理（具体以实际文件为准，第一步要先打印前几行确认列数）。

### 1.3 关键概念澄清（给 Claude Code，防止误解）
- **MIND 没有显式的新闻「发布时间」字段**。我们用 **「该 news 第一次出现在任何 impression 里的时间」作为发布时间的代理（proxy）**。这个要在 Step 1 预计算。
- **History = 长期 profile 的原料**；**当前 impression 之前的近期点击 = session state 的原料**。两者要分开。
- **本阶段所有「时间窗口」计算必须严格只用「当前时刻 t 之前」的数据**，禁止用未来信息（temporal leakage）。这是硬约束，见每个 Step 的提醒。

---

## 2. Step 1 — 数据加载与探查

### 目标
读入 MIND-small，解析成结构化对象，产出数据概况统计。**先理解数据，再处理数据。**

### 要做的事
1. 写 `src/load_data.py`：解析 `behaviors.tsv` 和 `news.tsv` 成 pandas DataFrame（或更高效的结构）。正确处理：空 History、空 Abstract、空 Entities、时间戳解析。
2. 预计算 **news 首次出现时间**（`first_seen_time`）：扫描所有 impression（train+dev），记录每个 news ID 第一次出现的 `Time`。存成 `data/processed/news_first_seen.parquet`。
3. 解析 Title Entities / Abstract Entities 的 JSON，抽出每条 news 的 `WikidataId` 列表，存成 news_id → [entity_ids] 的映射。
4. 打印数据概况（验收用）。

### 产出
- `src/load_data.py`
- `data/processed/news_first_seen.parquet`
- `data/processed/news_meta.parquet`（news_id, category, subcategory, title, abstract, entity_ids）
- 一份打印到 stdout 的概况报告

### 验收标准（打印这些数字给我看）
- behaviors 总行数（train / dev 各多少）
- 唯一 user 数、唯一 news 数
- History 为空的 user 占比（这是后面 cold-start 的基础）
- 每行 impression 平均长度、平均点击数
- Time 字段的最早 / 最晚时间戳（确认时间跨度）
- category 的分布（17 个左右，各占多少）
- Abstract 为空的 news 占比、Entities 为空的 news 占比

### ⚠️ 坑提醒
- 时间戳是 12 小时制带 AM/PM，用 `pd.to_datetime` 时指定 format，别让它猜错。
- News 可能在 behaviors 里出现但不在 news.tsv 里（或反之），统计一下这种 mismatch 比例。
- 不要在这一步做任何 target/context 构造，**只加载和探查**。

---

## 3. Step 2 — 4-Source Target 构造（本阶段最核心）

### 目标
对每一条 impression（一个 user 在时刻 t 的一次曝光），把「被点击的 news」拆成 4 个源各自的 target items。

### 定义（严格按这个实现，每条都对应报告 A.1）

对某条 impression：user `u`，时刻 `t`，clicked_news = 该 impression 里 Label=1 的 news 集合。先算这个 user 的：
- `history` = 第 4 列 History 的 news 列表
- `history_categories` = history 里每条 news 的 category，统计频次
- `top3_cat` = history_categories 中频次前 3 的 category
- `top5_cat` = 频次前 5 的 category

然后对 clicked_news 里的每条 news `c`，判断它属于哪些源（**允许一条 click 同时属于多个源**，本阶段先用「允许重叠」策略）：

| 源 | 判定条件 |
|---|---|
| **Trending target** | 在 `[t-1h, t]` 窗口内，`c` 属于全局 click 数 top-5% 的 news（见下方「全局 trending pool」算法） |
| **Personalized target** | `c` 的 category 或 entity ∈ 用户 `top3_cat`（category 命中即可，entity 命中为加分项可选） |
| **Exploratory target** | `c` 的 category **不属于** `top5_cat`（novel category click） |
| **Zeitgeist target** | `c` 的 `first_seen_time` 距 `t` < 24h **且** `c` 的某个 entity 在「`t` 所在那天」出现 burst（当天频次 ≥ 3× 该 entity 前 7 天日均频次） |

### 全局 trending pool 的算法（Trending target 用）
对每个时刻 t，要知道 `[t-1h, t]` 内每条 news 被点击了多少次。**高效做法**：
1. 把所有 impression 的 click 事件展开成 (news_id, time) 的事件流。
2. 按时间排序。
3. 对每条要判定的 impression（在 t），用滑动窗口或时间索引，统计 `[t-1h, t]` 内每条 news 的 click 次数。
4. 取该窗口内 click 数的 95 分位数为阈值，≥ 阈值的 news 构成 trending pool。
- **⚠️ temporal leakage 硬约束**：窗口严格 `[t-1h, t]`，**绝不能**用 t 之后的 click。实现时按时间正序处理，只累加已发生的事件。
- small 数据集时间跨度可能只有几天，1h 窗口内 click 数可能很稀疏 → 如果 trending pool 经常为空，**停下来告诉我**，我们会调窗口（如放宽到 [t-3h, t]）或调分位数。

### Entity burst 的算法（Zeitgeist target 用）
1. 对每条 news，已有 entity 列表（Step 1 产出）。
2. 把 (entity_id, news 首次出现的那天) 聚合，得到「每个 entity 每天出现在多少条 news 里」。
3. 对时刻 t 的某 entity：当天频次 vs `[t-7day, t-1day]` 的日均频次，比值 ≥ 3 即 burst。
- **⚠️ 同样禁止 leakage**：7 天均值只用 t 之前的 7 天。
- small 数据集时间跨度短，可能不足 7 天 → 若时间跨度 < 8 天，**停下来告诉我**，我们改用「全局日均」或缩短窗口。

### 产出
- `src/build_targets.py`
- `data/processed/targets.parquet`：每行一条 (impression_id, user_id, time, source, target_news_ids)，或宽表形式（每 impression 一行，4 列分别是 4 个源的 target 列表）。
- 一份 target 统计报告（验收用）。

### 验收标准 ★这是本阶段的 GO/NO-GO 关卡★
打印以下数字：
1. **每源平均 target items per user-session**（4 个数字）：
   ```
   Trending:     avg X.X targets / impression（仅统计有该源 target 的，和全体两种口径都报）
   Personalized: avg X.X
   Exploratory:  avg X.X
   Zeitgeist:    avg X.X
   ```
2. **每源「有至少 1 个 target」的 impression 占比**（4 个数字）—— 这反映源的稀疏程度。
3. 4 个源 target 的**重叠情况**（如 Trending∩Personalized 占比）。
4. **Exploratory 和 Zeitgeist 大概率会偏少** —— 这是预期内的，重点看它们的绝对数字。

### ★阈值判定（明确告诉我结论）★
> **Threshold：每源平均 ≥ 5 target items per user-session 才算通过。**
- 若 4 个源都 ≥ 5 → 报告「全部通过，可进入 Step 3」。
- 若某个源 < 5（**极可能是 Exploratory / Zeitgeist**）→ **不要自己改定义**，停下来报告是哪个源、差多少，并列出可选的放宽方案（下方），等我决定：
  - **Exploratory 放宽**：从 binary（不在 top5_cat）改为「连续 novelty」——`novelty = 1 − 该 category 在 history 占比`，target = novelty ≥ 0.5 的 click。
  - **Zeitgeist 放宽**：burst 阈值从 3× 降到 2×，或 24h 放宽到 48h。
  - **Trending 放宽**：窗口 [t-1h,t] → [t-3h,t]，或分位数 95% → 90%。
  - **合并源**：极端情况下把信号极弱的源暂并入相近源。

> ⚠️ 注意：MIND-small 时间跨度短、规模小，**Exploratory/Zeitgeist 很可能达不到 5**，这是已知风险。所以这个 threshold 的真正作用是**逼我们在第 2 周就决定放宽方案**，而不是卡死项目。报告数字即可，决定权在我。

---

## 4. Step 3 — 两个 Context 构造

### 目标
预计算两个**全局的、per-time 的** context（所有用户共享，不是 per-user）。它们是后续 prompt 的输入素材。本阶段只构造，不用。

### TRENDING CONTEXT
- 复用 Step 2 的「全局 trending pool」逻辑。
- 对每个**小时**时间桶（如 `2019-11-11 09:00`），算该桶 trending pool 里 news 的 category 分布 + 几个代表性标题，聚合成一段文本。
- 产出 `data/processed/trending_context.parquet`：(hour_bucket, context_text)。
- **⚠️ 同源复用**：这个 pool 和 Step 2 Trending target 用的是**同一套统计**，不要重复实现，抽成公共函数。

### ZEITGEIST CONTEXT
- 复用 Step 2 的 entity burst 逻辑。
- 对每个**天**时间桶，列出当天的 burst entities（+ 其 Label 文本），聚合成一段文本。
- 产出 `data/processed/zeitgeist_context.parquet`：(day_bucket, context_text)。

### 产出
- `src/build_context.py`（与 build_targets.py 共享统计函数，抽到 `src/stats_utils.py`）
- 两个 parquet 文件

### 验收标准
- 打印几个时间桶的 context 样例（让我肉眼看是否合理）。
- trending_context 覆盖的小时桶数、zeitgeist_context 覆盖的天数。
- 有多少比例的 hour bucket 的 trending context 是空的（若大量为空 → 窗口/分位数要调，停下来报告）。

### ⚠️ 坑提醒
- temporal leakage：context 在时刻 t 用的统计，只能基于 t 之前的数据。预计算时按时间正序。
- 这两个 context 全用户共享，**不要 per-user 重复计算**，否则极慢且没必要。

---

## 5. Step 4 — Baseline 1-3 检索

### 目标
建立三个**不需要训练**的对照基线，产出它们在 dev set 上的 retrieval 指标。这是后续 SFT/RL 的参照线。

### 准备：检索语料 + retriever
- **语料**：所有 news 的 `title + abstract`（拼接），作为被检索的文档库。
- **Retriever**：`BAAI/bge-base-en-v1.5`（sentence-transformers 加载），编码所有 news 成 768-dim 向量，建 FAISS 索引（`IndexFlatIP`，先用精确检索，small 数据量够快）。冻结，不训练。
- 同时建一个 **BM25** 索引（用 `rank_bm25` 或 `Pyserini`）。

### 三个 baseline
| Baseline | query 是什么 | 检索方式 |
|---|---|---|
| **B1: flat + BM25** | 用户 history 里 news 的 title 拼成的「profile 文本」 | BM25 |
| **B2: flat + BGE** | 同上 profile 文本编码成向量 | BGE dense |
| **B3: DMQR-style 模板** | 4 条**写死模板**的 query（见下），各检索 top-20 后合并 | BGE dense |

**B3 的 4 条模板 query**（固定字符串模板，不是模型生成）：
```
Trending:     "popular trending {top_category} news right now"
Personalized: "{top_category} news similar to what I usually read"
Exploratory:  "interesting news outside my usual {top_category} topics"
Zeitgeist:    "breaking news and current events happening today"
```
（`{top_category}` 用该用户 history 的 top category 填充。）

### 评估
- 对 dev set 的每条 impression，检索 top-20，算 **Recall@20** 和 **NDCG@20**，target 用 Step 2 的 4-source target（**分源报告 + 聚合报告**）。
- B1/B2 是单 query，target 用「全部 click」聚合算；B3 分 4 源各自检索、各自对该源 target 算 recall。

### 产出
- `src/run_baselines.py`
- `data/processed/baseline_results.json`：三个 baseline 的指标。
- 一张对比表打印出来。

### 验收标准
```
              Recall@20   NDCG@20
B1 flat+BM25     0.XX       0.XX
B2 flat+BGE      0.XX       0.XX
B3 DMQR (agg)    0.XX       0.XX
  ├ Trending     0.XX
  ├ Personalized 0.XX       ← 预期最高
  ├ Exploratory  0.XX       ← 预期最低
  └ Zeitgeist    0.XX
```
- **合理性检查**：B2（dense）通常应 ≥ B1（BM25）；B3 分源里 Personalized 应该是最高的，Exploratory 最低。如果不符合这个直觉，**停下来一起 debug**，可能是 target 构造或检索有 bug。

---

## 6. 整体目录结构（最终应该长这样）

```
project/
├── config.yaml                  # 所有路径、阈值、超参
├── data/
│   ├── MINDsmall_train/          # 原始数据（我手动放）
│   ├── MINDsmall_dev/
│   └── processed/                # 所有产出
│       ├── news_meta.parquet
│       ├── news_first_seen.parquet
│       ├── targets.parquet
│       ├── trending_context.parquet
│       ├── zeitgeist_context.parquet
│       └── baseline_results.json
├── src/
│   ├── load_data.py              # Step 1
│   ├── stats_utils.py            # 共享统计（trending pool / entity burst）
│   ├── build_targets.py          # Step 2
│   ├── build_context.py          # Step 3
│   └── run_baselines.py          # Step 4
└── reports/
    └── week1_2_summary.md        # 最后汇总所有验收数字
```

---

## 7. 执行顺序总结（给 Claude Code 的 checklist）

```
[ ] Step 0  确认数据在 ./data/ 下（没有就停下来找我）
[ ] Step 1  load_data.py → 打印数据概况 → 等我确认
[ ] Step 2  build_targets.py → 打印 4 源 target 统计 → ★阈值判定★ → 等我决定是否放宽
[ ] Step 3  build_context.py → 打印 context 样例 → 等我确认
[ ] Step 4  run_baselines.py → 打印 baseline 对比表 → 合理性检查
[ ] 汇总     reports/week1_2_summary.md 收集所有验收数字
```

**再次强调：每个 Step 做完停下，打印验收数字，等我确认。不要连续执行。遇到阈值不达标或合理性检查异常，停下来报告 + 给方案，不要自己改定义。**

---

## 8. 本阶段明确「不做」的事（防止 Claude Code 跑偏）
- ❌ 不训练任何模型（不 SFT、不 RL、不 fine-tune retriever）
- ❌ 不生成「我们自己的」query（B3 的模板 query 是写死的，不算）
- ❌ 不调用 GPT-4o / 不造 SFT 伪标签（那是第 3 周）
- ❌ 不上 MIND-large（先在 small 上验证逻辑）
- ❌ 不做 profile 的 LLM 摘要（那是后续；本阶段 profile 用 history 的 title 拼接即可）
- ❌ 不实现 diversity control / 不实现联合生成（后续阶段）
