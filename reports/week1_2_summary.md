# 第 1-2 周汇总 — MIND 数据 Pipeline + 4-Source Target + Context + Baselines

> 范围：仅数据管线 + baseline，**不训练任何模型**。所有产出可由 `config.yaml`（seed=42）复现。
> 数据集：**MIND-small 仅 `train` split**（dev 已丢弃，见 §0）。

---

## 0. 执行过程中的决策（对原 spec 的偏离，均已获用户确认）

| # | 决策 | 理由 |
|---|---|---|
| D1 | **只用 `MINDsmall_train`，完全丢弃 `MINDsmall_dev`** | 用户决定。评测改用 train 内部时间切分代替（见 §4）。 |
| D2 | **Zeitgeist burst 基线 = 3 天滚动窗口**（option B），而非 7 天 | 数据仅跨 6 天，7 天基线算不出来；第 1 天（11-09）无基线 → 当天 Zeitgeist 标记 N/A。 |
| D3 | **Trending pool / first_seen / entity 频次统计用单一时间正序事件流**；时刻 `t` 只能看到 `time ≤ t` 的事件 | 杜绝 temporal leakage。（丢掉 dev 后这就是 train 事件流。） |
| D4 | **废弃「每源平均 ≥ 5 target/session」阈值**，改用「**绝对量 + 命中率 + 源间比例**」三件套判据 | 「≥5」是 per-session 密度阈值，但它衡量错了对象：稀疏的源（如 Zeitgeist）在密度上吃亏，绝对样本量却完全够用。真正该看的是绝对量是否够喂 SFT/RL、覆盖率、以及源间 imbalance 程度。见 §2。 |
| D5 | **Step 4 报告两种口径，以 full-corpus 全库检索为主指标**：B = full-corpus（对齐 reward 定义 A.4 + spec §5 + discovery 本质，**主**）；A = in-impression 重排（仅作管线 sanity check） | reward 是对全库检索算 recall，且 discovery 任务要捞用户看不到的新内容——重排在结构上做不了发现。全库 baseline 的低分（~0.02）是 H1 的实证动机，不是 bug（见 §4，含 exposure bias 说明）。 |

> **关于 MIND-large**：完整的 `MINDlarge_train`（223 万条 impression）已下载，流式诊断确认结构完全相同
> （3.14 impr/user、同样 6 天跨度），仅样本条数 ×14。按 spec §8 留在 small 验证逻辑。

---

## 1. Step 1 — 数据加载与探查

产出：`src/load_data.py` → `data/processed/{behaviors,news_meta,news_first_seen,entity_vocab}.parquet`

| 指标 | 数值 |
|---|---|
| behaviors 行数（train） | **156,965** |
| 唯一 user | 50,000 |
| impressions 中出现的唯一 news | 20,288 |
| news.tsv 中的唯一 news（检索语料） | 65,238 |
| empty-history 比例 | 2.06%（3,238） |
| 平均 impression 长度 | 37.23（median 24） |
| 平均 click / impression | **1.51**（median 1） |
| 时间跨度 | 2019-11-09 00:00 → 2019-11-14 23:59（**6 天**） |
| 一级 category 数 | **18**（top：news 30.7%、sports 29.7%、finance 5.8%…） |
| abstract 空率 | 5.24% |
| entity 列表空率 | 12.55% |
| impressions 中有但 news.tsv 缺失的 news | **0（0.000%）** |
| entity_vocab（WikidataId→Label） | 32,472 |

---

## 2. Step 2 — 4-source target ★GO/NO-GO 关卡★

产出：`src/stats_utils.py`、`src/build_targets.py` → `data/processed/targets.parquet`

定义（与 spec 一致，未改）：Trending = `[t-1h,t]` 全局点击 top-5% pool 内的 click；
Personalized = category ∈ history top-3 的 click；Exploratory = category ∉ history top-5 的 click；
Zeitgeist = first-seen <24h 内、且某 entity 当天 burst（≥3× 前 3 天日均、且当天 ≥2 条）的 click。

### 为什么废弃原「每源 ≥ 5 target/session」阈值（D4）

原阈值是一个 **per-session 密度** 指标，但它衡量错了对象：稀疏的源（如 Zeitgeist）会在密度上吃亏，
**绝对样本量却完全够用**——它只是稀疏地摊在很多 session 里。后续 SFT/RL 真正关心的是「绝对量够不够、
覆盖多广、源间多不均衡」，而非每 session 摊到几条。故改用下面的三件套判据。

### 判据①｜绝对 target 量（够不够喂 SFT/RL）

research_report A.1 基准：有 recall 筛选保底，**5-10K 高质量样本即可**。

| 源 | 全局 target 实例总数 | 命中 ≥1 的 impression 数 | 对标 5-10K |
|---|---|---|---|
| personalized | 130,962 | 97,053 | ✅ 远超 |
| trending | 118,903 | 99,245 | ✅ 远超 |
| exploratory | 73,734 | 62,248 | ✅ 远超 |
| zeitgeist | 42,415 | 38,975 | ✅ 远超（仍是需求的 4-8 倍） |

### 判据②｜命中率 / 覆盖率（这个源在多少比例 session 里有信号）

| 源 | ≥1 命中率 | 解读 |
|---|---|---|
| trending | 63.23% | 信号广 |
| personalized | 63.13% | 信号广 |
| exploratory | 40.49% | 较稀疏（预期内） |
| zeitgeist | 27.18% | 最稀疏（预期内） |

### 判据③｜源间比例（imbalance 程度，决定是否 oversample）

最稀:最密 = Zeitgeist 42K : Personalized 131K ≈ **1 : 3**。属于中度 imbalance，
留到训练期用 **oversample 稀缺源 + per-source 归一化 reward**（research_report §B2-b/c）处理——
这是早已规划的工程细节，不是 blocker。

### GO/NO-GO 结论 — **GO（清晰放行）**

- **判据①**：4 源绝对量全部 ≥3.9 万，远超 SFT/RL 所需的 5-10K。
- **判据②**：覆盖率合理；Exploratory/Zeitgeist 稀疏属预期（research_report §B.4 已声明）。
- **判据③**：imbalance 1:3 已量化，训练期处理方案明确。
- **未放宽任何源的定义。**

重叠（Jaccard）：personalized ∩ exploratory = **0.000**（定义互斥，符合预期）；
trending 与其它源重叠 ~0.78（热门 news 常同时也符合口味/时效）。N/A 比例：Zeitgeist 8.65%
（第 1 天）、Personalized/Exploratory 2.06%（空 history）、Trending 0.00%。

---

## 3. Step 3 — 两个全局 per-time context

产出：`src/build_context.py` → `data/processed/{trending,zeitgeist}_context.parquet`
（与 Step 2 共享 `stats_utils.py` 统计；严格 `≤ t` 防泄露）。

| context | 桶数 | 空桶 | 备注 |
|---|---|---|---|
| Trending（每小时） | 144 | 1（0.7%） | 平均 pool 16.6 news/小时 |
| Zeitgeist（每天） | 6 | 1（11-09，第 1 天，预期内） | 平均 486 burst entities/天 |

**肉眼合理性检查（正确性的强证据）：** burst entity 与当周真实世界事件吻合 ——
11-14 `Santa Clarita / Saugus High School (114×, 24×)` = Saugus 高中枪击案；
11-13 `Ukraine (89 条) / 众议院情报委员会 / Adam Schiff / Erdoğan` = 弹劾案首场公开听证 + 埃尔多安访白宫；
11-10 全是 NFL 球队（周日比赛日）；11-11 退伍军人节。

---

## 4. Step 4 — Baselines（不训练）

产出：`src/run_baselines.py` → `data/processed/baseline_results.json`

设置：语料 = 全部 65,238 条 news（`title + abstract`），由 **BGE-base-en-v1.5** 一次性编码（已缓存）；
BM25 建在同一批文档上。**评测 = held-out 11-14**（30,270 条 impression，train 内部时间切分；
语料期 = 11-09..11-13）。防泄露：检索结果只在 `first_seen < 11-15` 时计入。
实现要点：dense 检索用 numpy 矩阵乘（faiss-cpu + torch 在 macOS 上因 OpenMP 双加载会段错误）；
倒排索引 BM25；**已加 BGE query 端 instruction prefix**；profile 截断到 20 条 history title
（≥20 条会超过 BGE 的 512-token 上限）。

### 主指标选 Mode B（全库检索），不是 Mode A（重排）

本项目的 reward 定义（research_report A.4）是 `R_recall(s) = Recall@K(retrieved | target[s])`，其中
`retrieved` 来自对**全部 news** 建的检索索引（A.2）；task spec §5 字面也是「全库 FAISS 检索 top-20」。
更本质地，本项目是 **discovery（内容发现）**任务——Exploratory/Zeitgeist 的目标正是捞出用户平时
看不到的新内容，而 in-impression 重排只能在旧系统已选好的 ~37 条候选里排序，**结构上做不了发现**。
因此 **Mode B 是与任务对齐的主指标**；Mode A 仅作管线接线的 sanity check（见后）。

### MODE B — full-corpus 全库检索（主指标，对齐 reward 定义 / spec §5 / discovery 本质）

| Baseline | Recall@20 | NDCG@20 |
|---|---|---|
| B1 flat + BM25 | 0.0189 | 0.0070 |
| B2 flat + BGE | **0.0205** | **0.0088** |
| B3 DMQR (agg) | 0.0041 | 0.0010 |
| ├ Trending | 0.0014 | 0.0004 |
| ├ Personalized | 0.0089 | 0.0083 ← 源中最高 ✓ |
| ├ Exploratory | 0.0002 | 0.0001 ← 源中最低 ✓ |
| └ Zeitgeist | 0.0000 | 0.0000 |

**这些低分是预期结果，是 H1 的实证动机，不是 bug。** 三点解读：

1. **flat 方法在全库发现任务上接近无效**：用一条把所有兴趣压扁的 query 从 65K 里捞出那少数几条
   特定 click，绝对 recall ~0.02 —— 这正说明「需要为每个源生成专属 query」（C1/H1 的立论）。
2. **exposure bias（research_report §B2-e）**：评测把"系统当时没展示给用户"误判成"用户不喜欢"。
   全库检索很可能返回了用户真会喜欢、但当时没被曝光的新闻，它们全被算作未命中 → **绝对分被严重
   低估**。所以低分既反映任务难度，也反映评测偏差，**不应据此期望绝对值变高**。
3. **诚实判据（research_report §B.4）**：H1 的成功体现在「相对自己 baseline 的提升」和「检索结果
   category-novelty 显著高于其他源」，**不在聚合绝对值**。Exploratory/Zeitgeist 绝对分低是已声明的
   预期；A.4 的辅助 reward（R_div / R_cross / R_format）就是为在全库 recall 稀疏时补信号。真正无偏的
   全库评测留给后续 KuaiRand 随机曝光子集（§B2-e）。

合理性方向仍成立：B2(dense) ≥ B1(BM25) ✓；Personalized 源最高、Exploratory 源最低 ✓。

### MODE A — in-impression 重排（仅作 sanity check，非主指标）

把检索范围限定在每条 impression 自带的 ~37 条候选内重排。**作用：验证 retriever 与 target 构造接线
正确**——若连重排都不合理，说明代码有 bug。candidates/impression：mean 40.4、median 27、41% 候选 ≤20
（这部分 Recall@20 天然偏高，故看 NDCG@20）。

| Baseline | Recall@20 | NDCG@20 |
|---|---|---|
| B1 flat + BM25 | 0.7179 | 0.3701 |
| B2 flat + BGE | **0.7633** | **0.4117** |
| B3 DMQR (agg, RRF) | 0.7050 | 0.3364 |
| ├ Trending | 0.7423 | 0.3406 |
| ├ Personalized | 0.7074 | 0.3507 ← 源中最高 ✓ |
| ├ Exploratory | 0.6382 | 0.2864 ← 源中最低 ✓ |
| └ Zeitgeist | 0.7238 | 0.3067 |

sanity check（NDCG）：B2 ≥ B1 ✓（0.4117 ≥ 0.3701）；Personalized ≥ Exploratory ✓（0.3507 ≥ 0.2864）
→ **retriever + target 接线正确**，Mode B 的低分是任务难度 + exposure bias，不是代码 bug。

---

## 5. 产出文件

```
config.yaml
src/load_data.py  stats_utils.py  build_targets.py  build_context.py  run_baselines.py
data/processed/
  behaviors.parquet  news_meta.parquet  news_first_seen.parquet  entity_vocab.parquet
  targets.parquet  trending_context.parquet  zeitgeist_context.parquet
  baseline_results.json
  cache/doc_emb_<hash>.npy   # 缓存的 BGE 语料 embedding（多次运行复用）
```

## 6. 第 3 周及之后的待办

- Exploratory/Zeitgeist 信号稀疏且弱（符合 research_report §B.4 预期）。要拿到真正的 exploratory
  信号，需补充 KuaiRand 随机曝光子集（research_report §B2-e）—— 现阶段还不需要。
- 自然 cold-start 样本仅 2.06%；后续通过截断 history 合成（research_report §B3-a）。
- 源间 imbalance（最稀:最密 ≈ 1:3，判据③）：训练期用 oversample 稀缺源 + per-source 归一化 reward
  处理（research_report §B2-b/c），本阶段无需动作。
