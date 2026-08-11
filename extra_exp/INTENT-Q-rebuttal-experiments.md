# INTENT-Q 补充实验规格（Rebuttal / Camera-ready 用）

> **交付对象**：Claude Code
> **目标**：补齐审稿意见中指出的、**仅依赖本仓库现有代码与数据**即可完成的实验。
> **明确排除**：与外部论文（SASRec / TIGER / NRMS / BM25 / kNN-Embed 等）的对比实验**不在本文档范围内**，稍后单独处理。本文档只做"我们自己方法内部的自洽性、可信度与机制证据"。

---

## 0. 执行前置：代码勘察

在动手前先输出一份 `RECON.md`，说明：

1. 训练入口、评测入口脚本路径，以及各自的 CLI 参数。
2. 意图标签构造代码在哪（Beauty / MIND 的规则实现），ESCI 的标注读取在哪。
3. 检索索引是如何建的（faiss? 全量 dense matmul?），单次全目录检索的耗时。
4. 现有 checkpoint 清单：每个任务的 trained per-intent、trained single-query、base 分别在哪，训练到第几步，用的什么 seed。
5. 现有评测输出的中间产物格式——**关键**：现在的评测是否保存了每条 query 的完整 ranked list（或至少 top-1000 + 目标的全局 rank）？如果没有，第一步就是把评测改造成落盘中间产物，后续 A、C 组实验全部基于中间产物离线计算，不要每个实验重跑检索。

**中间产物统一格式**（后续所有实验都基于它，不要绕过）：

```jsonl
{"task": "beauty", "row_id": "...", "arm": "intentq_trained",
 "gold_intent": "complementary",          // 仅诊断用，评测时禁止读取
 "intent": "trending",                     // 这条 query 属于哪个 lane
 "query_text": "...",
 "query_len_words": 12,
 "query_emb": [...],                       // 或存 emb 的路径/索引，别塞进 jsonl
 "topk_ids": [...],                        // top-1000
 "topk_scores": [...],
 "target_ids": ["..."],                    // 多正例任务是列表
 "target_global_ranks": [734],             // 全目录 rank，1-based
 "catalog_size": 43982}
```

---

## 1. 全局约定

- **种子**：默认单一 seed（42），与现有实验保持一致，不做多 seed 重跑。
- **不确定性量化**：改用 **per-row paired bootstrap**——在测试集行上有放回重采样 10k 次，对同一批已落盘的结果离线计算。这不需要重跑任何训练或检索，却足以判断第三位小数上的差异是否可解释。所有主表数字附 95% CI，关键对比附 p 值。
- **评测解码**：主结果统一用 greedy decoding，消除采样方差，这样单次运行的数字是可复现的。若某个 arm 必须用温度采样（如 B2），单独注明并在该实验内跑 3 次取均值。
- **输出目录**：`results/rebuttal/<EXP_ID>/`，每个实验产出
  - `raw/`（中间产物 jsonl）
  - `table.csv` + `table.md`（可直接贴进论文的表）
  - `NOTES.md`（一段话结论 + 反直觉之处 + 是否支持原文主张）
- **显著性**：关键对比（INTENT-Q vs 各 baseline）跑 paired bootstrap 给出 p 值和 95% CI，写进 `table.md` 脚注。差异落在 CI 内的一律在正文写成 tie，不要用"略优于"这类措辞蒙混。
- **禁止事项**：任何"评测时使用 gold intent label"的路径必须在代码里显式标记 `# ORACLE — diagnostic only`，且默认关闭。

---

## 2. A 组：评测协议修复（**最高优先级，先做这组**）

### A1. 端到端无 oracle 融合评测 ⭐ 最关键

**背景**：现在 Table 2/3/4 的 MACRO 是"用 ground-truth 意图标签选择该看哪条 lane"，等于 oracle routing；而 Beauty/MIND 的意图标签本身由目标物品属性定义，等于泄漏答案属性。这是最致命的质疑，必须正面回答。

**要做的事**：实现一个不使用任何意图标签的端到端评测。

对每条测试样本：
1. 跑全部 m 条 intent query，得到 m 个全目录 ranked list。
2. 用以下 4 种融合策略各产出一个最终列表：
   - `rrf`：Reciprocal Rank Fusion，`score(x) = Σ_j 1/(k + rank_j(x))`，k=60（另跑 k=10, 60 两档）
   - `interleave`：轮询交错取（lane1 top1, lane2 top1, ... ），去重
   - `zmax`：每条 lane 的相似度分数做 z-norm 后取 max
   - `budget_split`：每条 lane 各取 top-⌈K/m⌉，拼接去重补齐到 K
3. 对**真实观测到的目标**（Beauty 的 held-out 购买 / MIND 的被点击文章 / ESCI 的该 query 全部正例）算指标，**全程不读 intent label**。

**对照 arms**（同一张表）：
- `no-generation`（concat-ctx / raw query）
- `trained single-query`
- `base per-intent + fusion`
- `INTENT-Q + fusion`（4 种融合各一行）
- `INTENT-Q + ORACLE routing`（= 论文现有数字，作为**上界**报出）

**指标**：NDCG@10、Recall@10、Recall@100、MRR、HR@10。三任务都算。

**产出表格式**：

| Task | Arm | Fusion | NDCG@10 | Recall@10 | Recall@100 | MRR | p vs single-query |
|---|---|---|---|---|---|---|---|

**必答的分析**（写进 `NOTES.md`）：
- `INTENT-Q + best fusion` 与 `trained single-query` 的差距是多少？显著吗？
- `ORACLE routing` 与 `best fusion` 的 gap 有多大？**这个 gap 就是原文 MACRO 数字中来自 oracle 的部分，必须诚实量化并写进论文。**
- 融合后 top-10 里各 lane 贡献的比例（用 gold_intent 做事后诊断，标注 oracle-only）。

**如果 fusion 打不过 single-query**：不要隐瞒。改写论文主张为"decomposition 提升的是 per-intent 可达性 / 候选池覆盖率（recall-oriented），端到端单列表下需要更好的融合或重排"，并把 Recall@100 作为主指标。这依然是可发表的诚实结论，比被审稿人抓到强得多。

---

### A2. 三任务统一报告两种平均口径

现在只有 MIND 报了 natural-frequency weighted。补齐 Beauty 和 ESCI。

用 Table 1 的份额加权：
- Beauty: Personalized 18.9 / Complementary 29.6 / Trending 36.7 / Brand-loyalty 14.8
- ESCI: Exact 76.1 / Substitute 21.6 / Complement 2.3

**预期**（我手算过，请核对）：ESCI 上 `raw query` 加权约 0.4348，`INTENT-Q` 约 0.4365 —— 几乎持平。这个数字必须自己先报出来，并在正文里说明为什么 MACRO 才是这个任务的合理口径（Complement 是稀有但商业价值高的关系）。**不要让审稿人替你算出来。**

产出：给每张主表加两列 `MACRO` / `Nat.-freq wtd.`。

---

### A3. 置信区间 + 测试集规模披露

**纯离线，不需要重跑任何东西。**

1. 写一个 `bootstrap.py`，输入是任意两个 arm 的 per-row 指标（从 A1 落盘的中间产物读），输出配对差值的 95% CI 与 p 值（10k resample）。
2. 所有主表补 95% CI；关键对比补 p 值脚注。
3. 主结果统一 greedy decoding，正文明确写出，这样单次运行的数字可复现。
4. 产出 `dataset_stats.md`：三任务的 train / val / test 行数、每意图行数、目录规模、MIND 平均候选池大小、ESCI 平均正例数（按 relation 分）、平均历史长度。**Beauty 的测试集规模论文里完全没写，必须补。**

> 特别注意：Beauty 表里 0.032 vs 0.033、ESCI 里 0.5272 vs 0.5287 这类第三位小数的差，在当前样本量（ESCI 仅 400 query）下大概率落在 CI 内。跑完之后老实把 tie 写成 tie——ESCI 那两栏论文正文其实已经承认是 ties 了，主表也该一致。
>
> 另外：MIND 每意图 512 条、ESCI 400 条 query 这个规模本身偏小。如果扩大测试集的成本可接受（评测不用训练，只是多跑检索），把 ESCI 扩到 1000+ query、MIND 扩到每意图 1000+ 条，比跑多 seed 更能收紧 CI，性价比高得多。

---

## 3. B 组：消融补全（隔离真正的变量）

### B1. 单 query + 意图标签输入 ⭐

**目的**：现在无法区分增益来自「检索路径数 m>1」还是「意图标签本身携带的信息」。这是 reviewer W2 的核心。

**做法**：训练一个 single-query 策略，但输入里**同样给出意图标签**（`π(c, i_j) → 一条 query`，但只召回一次；训练时每行仍只有一个激活意图）。评测走 A1 的无 oracle 协议。

- 若 B1 ≈ INTENT-Q → 增益主要来自意图信息，"路径数是设计变量"的主张需要大幅弱化。
- 若 B1 ≪ INTENT-Q → 论文主张成立，这是**最强的证据**，务必进主表。

**范围：只在 Beauty 上跑（1 TR）。** 四个意图相距最远、论文自称效应最强，最容易看出差别；若 Beauty 上都分不开，另两个任务更不会分开。结论成立后再决定是否扩到 MIND。

### B2. 温度采样多路径（纯多路径，零意图信息）

用 trained single-query 策略，温度采样 m 条 query，各自独立检索，走 A1 融合协议。这是"多路径但无意图分解"的对照。**纯推理，无需训练**，三任务都跑，m 与该任务意图数一致。采样 3 次取均值。

### B3. Retriever instruction 变体（低成本替代方案）

Qwen3-Embedding 是 instruction-aware 的。做法：单条生成 query + m 个不同的 retriever instruction（每个意图一句），一次生成、m 次 embedding。

**先跑零样本版**（用现有 trained single-query 的输出 + m 个 instruction，纯推理，几乎免费）。只有当零样本版结果有希望时，才考虑追加训练版。

评测走 A1。同时记录相对 m 次 4B 前向的成本比。即便效果略差，"用 1/m 的生成成本拿到 x% 的收益"也是有价值的正文内容，且能主动回应"部署代价"质疑。

### B4. 补齐 Table 2 的 per-intent 列 ⭐

Beauty 表里 single-query arms 的 per-intent 全是 `n/a`，但 MIND 表做到了。Beauty 恰恰是论文声称效应最强的任务，缺这一列会被认为是刻意回避。

**做法**：把 single-query arm 的那一条 ranked list，按每个意图各自的测试子集分别打分（和 MIND 表 3 完全同样的做法）。补上：
- `Concat-ctx`
- `Base single-query`
- `Trained single-query (step 240)`

预期能看到和 MIND 一样的模式：Personalized / Brand-loyalty 相对高，Complementary / Trending 接近 0。**这是"稀释集中在非主导意图"最直接的证据，白白空着太可惜。**

### B5. ESCI trivial pipeline 基线

§8.1 显示训练后的策略在 ESCI 上学到的就是"Exact/Substitute 原样复制、Complement 扩写"。那就做一个无 RL 的手工流水线：
- Exact lane = 原始 query 原样
- Substitute lane = 原始 query 原样
- Complement lane = 用 base 模型 prompt 一次改写（prompt 里明确说"生成配件/耗材/搭配品的检索词"）

若这个 trivial pipeline ≈ INTENT-Q，就必须在正文说明"ESCI 上 RL 的贡献是自动发现了 null action，而非超过手工规则"。这个自我披露反而能强化 §8.1 的叙事。

---

## 4. C 组：直接测量 structural dilution（成本极低，收益极高）

现在 "structural dilution" 全靠结果反推。这组把"我们观察到 A 所以机制是 B"变成"我们直接测到了 B"。全部基于 A1 落盘的中间产物离线算，**不需要重跑任何检索**。

### C1. Query embedding 几何

- m 条 intent query embedding 的两两余弦距离矩阵（三任务各出一张热力图）。
- 每条 intent query 与 single-query arm 的 embedding 的余弦相似度。
- 对比 `base per-intent` vs `INTENT-Q trained`：**训练后 m 条 query 的分散度应该显著增大**。报 mean pairwise distance 的前后对比 + 显著性。

### C2. 召回列表重叠

- m 条 lane 的 top-10 / top-100 两两 Jaccard 重叠率。
- Rank-Biased Overlap (RBO, p=0.9)，比 Jaccard 更敏感。
- 对照：单 query 温度采样 m 条（B2）的重叠率——**如果 INTENT-Q 的重叠显著低于 B2，就直接证明了意图分解带来的是真正不同的目录区域，而不是采样噪声。**

### C3. 主导意图归属分析

对每条测试样本，找出 single-query 的 embedding 最接近哪条 intent query。统计这个分布，验证它是否系统性地偏向 Personalized / Exact（即"主导方向"）。**这是 "dominant intent controls the neighborhood" 这句话第一次被真正测量。**

### C4. 目标 rank 的分布迁移

画目标全局 rank 的直方图 / CDF：`base per-intent` vs `INTENT-Q`，按意图分开。重点看 Beauty 的 Complementary lane——如果确实有 6× 提升，rank 分布应该有可见的整体左移，而不只是头部几个样本变好。

---

## 5. D 组：奖励设计（把第三个贡献坐实）

§8.2 自己承认 dense reward 不是受控对比，但 abstract 仍把它列为核心贡献。要么补实验，要么降级表述。

### D1. Matched pure-NDCG 对照 ⭐（已压缩范围）

**只改 reward 一项**，其余（base model、intent set、retriever、训练预算、数据、seed、所有超参）完全一致。

**只在 Beauty 上跑，只跑两个 arm**：
- `0.6·NDCG@500 + 0.4·grank`（当前，已有 checkpoint，无需重跑）
- `1.0·NDCG@500`（pure NDCG）← 唯一的新训练

即 **1 TR**。理由：
- 论文的核心论证是"NDCG 单独用会卡在零奖励区"，Beauty 最能体现——44k 目录、单正例、目标初始 rank 普遍在几千位，正是 NDCG@500 恒为零的区域。
- ESCI 反而最不适合做这个对照：§8.2 自己说 grank 已饱和到 0.992，正例本来就靠前，pure-NDCG 在那里未必吃亏，跑了说服力也弱。
- `1.0·grank` 这条 arm 砍掉，它回答的不是论文提出的那个问题。

**主要产出是训练曲线，不是终点数字**：pure-NDCG arm 的 reward / 目标平均 rank / 非零奖励样本占比 随步数的曲线。如果它在前若干百步确实平坦而 combined arm 已经开始爬升，这张图就足以支撑 §8.2 的机制主张，且比任何终点表格更有说服力。

### D2. 权重敏感性（已压缩范围）

**只在 Beauty 上跑 α ∈ {0.4, 0.8}**（α = NDCG 权重），加上已有的 0.6，共 3 个点，其中 2 个是新训练 → **2 TR**。

目的只是证明"这是个平坦的最优区，不是恰好调对了"，三个点足够。另两个任务不跑，正文照实写"系数直接沿用未重调"——这本来就是论文原话，现在至少有一个任务的证据支撑。

> 原计划的 6×+3+3 = 12 TR 网格性价比最低，且审稿人并未直接要求，已砍。

### D3. Train/eval cutoff 错配（可选，1 TR）

Beauty 训练用 NDCG@500 但评测用 NDCG@10。若预算允许，补一个训练即用 NDCG@10 的 Beauty arm。

**即使不跑也必须做的事**：在正文说明为什么 MIND 用 @10 而 Beauty/ESCI 用 @500（现在完全没给理由，这是个纯写作缺口，零成本可补）。

---

## 6. E 组：基线稳定性（消除"基线没调好"的质疑）

### E1. Beauty single-query 基线重跑

现状：晚期 checkpoint 退化（长度爆到 token budget、format validity 崩溃），只能报 step 240 的最佳验证点，导致两个 arm 不在同一 optimizer step 上读数。这是审稿人明确点名的问题。

**做法**：加入以下任一/全部稳定化手段后重跑到与 INTENT-Q 相同的步数：
- length penalty（超过阈值线性扣分）
- repetition penalty / n-gram 重复惩罚
- 更强的 format reward 权重
- 提高 KL 系数

**目标**：给出一个 matched-step 的公平对比。即使重跑后 single-query 变强，只要 INTENT-Q 仍领先，论文的可信度反而大幅提升；如果重跑后差距消失，那也必须知道。

同时产出：两个 arm 的 response length 与 format validity 随训练步数的曲线（放附录）。

---

## 7. F 组：可复现与呈现（低成本，但直接影响 presentation 分）

### F1. 意图标签冲突裁决规则

Table 1 各任务份额加总恰好 100%，说明是互斥单选。但规则显然可以同时命中（一件商品可以既是热销、又来自信任品牌）。

**要做的**：
1. 从代码里把实际的裁决逻辑（优先级？先到先得？）抽出来，写成正文可用的规则说明。
2. 统计**多规则同时命中的样本占比**，以及不同裁决顺序下 Table 1 分布的变化（敏感性分析）。
3. 正文措辞修正：Table 1 是"被标注行为的分布"，不是"用户需求的分布"。

### F2. 生成 query case study ⭐

论文以"可读的自然语言 query"为卖点，却**一个例子都没有**，只有词数统计。这非常反直觉。

产出 `case_studies.md`：三任务 × 每个意图 × 3 个样本，每个样本包含
- 输入 context（截断展示）
- base zero-shot 生成的 query
- INTENT-Q 生成的 query
- 目标物品
- 两者下目标的 rank

挑选原则：既要有成功案例，也要挑 1–2 个失败案例（尤其 ESCI Substitute、MIND Personalized 这两条已知没赢的 lane）。

### F3. 超参与 prompt 附录

写 `appendix_repro.md`，包含：GRPO group size、rollouts 数、KL 系数、learning rate、batch size、epochs、采样温度/top-p、max new tokens、format reward 的**精确定义**、每个任务每个意图的完整 prompt 模板、MIND 候选池构造方式、ESCI 10,201 query 的筛选条件、硬件与训练时长。

> Reproducibility Statement 现在声称"§3–§6 已给出这些"——事实上没有，这属于 overclaim，必须一并修正。

### F4. 训练曲线

三任务的 reward / NDCG / grank / format-validity / response-length 随步数的曲线，per-intent 分开画。附录用。

### F5. 延迟与成本

测量并报告（单请求，固定硬件）：
- 生成延迟：single-query vs INTENT-Q（m 次前向），P50 / P95
- 检索延迟：1 次 vs m 次
- 融合开销
- 总 latency 与相对成本倍数
- B3（instruction 变体）的成本对比

论文主张"路径数是设计变量"，就必须诚实给出这个变量的代价。

### F6. Figure 1

`figs/overview.pdf` 目前是占位符，提交稿里没有图但正文引用了三次。**这一项本身就足以让审稿人判定投稿不完整。** 优先级等同 P0。

---

## 7.5 G 组：第二份 review 暴露的漏项（补充加入）

> 来源：paperreview.ai 的意见。以下四项在原规格中未覆盖，其中 G2、G4 优先级较高。

### G2. 跨 retriever 鲁棒性 ⭐ 便宜且回应"frozen retriever 限制普适性"

**关键点：不需要任何重新训练。** 直接取 INTENT-Q 已生成好的 query（A1 中间产物里就有），用另一个 encoder 重新编码目录并重排即可。

**做法**：换 2 个 retriever（如 BGE-M3 / E5-large），对每个：
1. 用新 encoder 重建目录索引（一次性 embedding pass）。
2. 用**已有的**生成 query 重新检索、重新算指标。
3. 对比 arm：`no-generation` / `trained single-query` / `INTENT-Q`，全部走 A1 的无 oracle 融合协议。

**要回答的问题**：decomposition 的增益是否在策略**未曾训练过**的 retriever 上依然成立？
- 若成立 → 强有力地说明增益来自意图分解本身，而非对 Qwen3-Embedding 几何的过拟合。这是很有分量的结果。
- 若消失 → 必须在 Limitations 中明确写出"增益与训练所用 retriever 绑定"。

先在 Beauty 上做（目录最小、效应最强），有结果再扩。

### G3. 自适应 intent gating（成本故事）

审稿人明确问了"是否尝试过 gating 跳过低效 lane"。这直接关系到 §F5 的部署代价论证。

**最简版本（几乎免费）**：不训练 gate，先做**离线上界分析**——基于 A1 的中间产物，统计若只跑 top-k 条 lane（k=1,2,3）能保留多少融合后的指标。lane 的选择规则可以先用几个启发式：
- 历史长度 / 是否有 session 信号
- 各 lane query embedding 与 context embedding 的相似度
- 各 lane 检索得分的最大值（置信度代理）

**产出**：一条"保留指标 % vs 平均 lane 数"的曲线。如果能用 2 条 lane 保住 90% 的增益，那部署代价的质疑就基本化解了，且这条曲线本身值得进正文。

> 训练一个真正的 gate 属于 Tier 3，非必要。离线上界分析已足以回答该问题。

### G4. 无意图标签的通用分解基线（强化原 B2）

审稿人指出 B2 那种温度采样太弱，不能代表 IR 领域的分解类方法（ReDI / MQ4CS 风格）。**这个基线可以完全在本仓库内实现，不需要外部代码。**

**做法**：prompt base 模型把 context 分解为 m 个**不同侧面**的检索 query（不给任何意图标签、不使用你的 taxonomy），各自独立检索，走 A1 融合协议。可选再训练一个同样设置的 GRPO 版本（Tier 3，1 TR）。

这与 B1 形成互补的双向夹逼：
- B1 = 有意图信息、单路径
- G4 = 多路径、无意图信息（且是强版本，不是采样噪声）
- INTENT-Q = 两者兼有

三者齐了，"显式意图 taxonomy 的增量价值"就有了干净的定量答案。**B2 保留作为最弱对照即可，G4 才是进正文的那一个。**

### G5. 融合列表的多样性与覆盖率（可能是正面结果，目前完全没打这张牌）

审稿人在 broader impact 里担心 Trending lane 曝光过度导致 popularity bias。但反过来看，这很可能是 INTENT-Q 的一个**未被声明的优势**。

**基于 A1 融合结果离线计算**（零成本）：
- 目录覆盖率（aggregate diversity）：全测试集上被召回进 top-10 的 unique item 数
- 流行度偏置：top-10 物品的平均流行度分位数
- 类目熵 / 品牌熵
- Gini 系数（曝光集中度）
- 各 lane 对最终 top-10 的贡献占比

对比 `single-query` vs `INTENT-Q`。**如果 INTENT-Q 在同等或更好的准确率下显著提高了覆盖率、降低了流行度偏置**，这是一个论文目前完全没有主张的额外卖点，而且与"探索性 / 突发事件意图被结构性稀释"的核心叙事高度自洽。即便 A1 的准确率结果不理想，这组指标也可能救回论文的定位。

---

## 8. 成本分档与执行顺序

### 计价单位

**1 TR = 一次完整的 GRPO 训练运行**（单任务、单配置、跑到当前论文使用的步数）。

成本几乎全部来自 GRPO 中每个 prompt 采 G 条 rollout 的 4B 生成。**检索本身不是瓶颈**：retriever 冻结，item embedding 建一次索引永久复用，205k × 2560 的一次 matmul 在 GPU 上是毫秒级。所以判断一个实验贵不贵，只看它需不需要新开训练。

### 分档

#### Tier 0 — 免费（纯离线后处理，~0 TR，几小时 CPU）

全部基于 §0 落盘的中间产物计算，不跑任何模型：

`A1` 融合评测（若中间产物已备齐）· `A2` 两种平均口径 · `A3` bootstrap · `B4` 补 Table 2 per-intent · `C1` embedding 几何 · `C2` 列表重叠 · `C3` 主导意图归属 · `C4` rank 分布迁移 · `F1` 冲突统计 · `F3` 超参附录 · `F4` 训练曲线（从已有日志画）· **`G3` gating 离线上界** · **`G5` 多样性与覆盖率**

> **这一档就能回应两份审稿意见里过半的问题，且不花算力。优先榨干。**

#### Tier 1 — 只需推理（合计 ≈ 0.7 TR）

`B2` 温度采样多路径 · `B3` instruction 变体零样本版 · `B5` ESCI trivial pipeline · `F2` case study · `F5` 延迟测量 · `A1` 若需重跑推理 · **`G2` 跨 retriever（只需重建索引 + 复用已有 query）** · **`G4` 通用分解基线零样本版**

#### Tier 2 — 关键新训练（合计 ≈ 3 TR）

| 实验 | 范围 | 成本 |
|---|---|---|
| `B1` 单 query + 意图标签 | 仅 Beauty | 1 TR |
| `E1` Beauty 基线加长度控制重跑 | 仅 Beauty | 1 TR |
| `D1` pure-NDCG 对照 | 仅 Beauty | 1 TR |

#### Tier 3 — 可选（合计 ≈ 4 TR）

`D2` 权重敏感性 Beauty α∈{0.4, 0.8}（2 TR）· `D3` train/eval cutoff 对照（1 TR）· `G4` 通用分解基线的训练版（1 TR）

### 两套预算

**最小可行集 ≈ 3.7 TR** = Tier 0 + Tier 1 + Tier 2 + `F6`（Figure 1）

这一套覆盖了两份审稿意见中所有 P0 项：oracle 路由（A1）、Table 2 空缺（B4）、加权口径（A2）、变量隔离（B1 + G4 零样本版）、稀释机制的直接证据（C 组）、基线稳定性（E1）、reward 受控对照（D1）、**跨 retriever 鲁棒性（G2）**、**部署代价（F5 + G3）**。

**完整集 ≈ 7.7 TR** = 最小可行集 + Tier 3

> 对照：原始文档在 5-seed + 全网格设定下约需 25 TR。砍掉的部分没有一项是两份审稿意见明确点名的。
> 注意 G 组新增四项里有三项落在 Tier 0/1，总预算只涨了约 0.2 TR。

### 执行顺序

1. **§0 中间产物落盘改造** ← 一切的前提，务必先做。做完之后 A1 / A2 / C 组 / G3 / G5 共用同一批产物，边际成本归零；不做则 A1 要把所有 arm 的推理重跑一遍。
2. Tier 0 全跑完，重点看 `A1`。
3. **在这里停下来判断**：若 `A1` 的无 oracle 融合结果与论文主张冲突，Tier 2/3 的设计需相应调整，不要盲目往下跑。此时 `G5` 的多样性结果可能提供替代定位。
4. Tier 1，其中 `G2` 跨 retriever 优先（便宜且分量重）。
5. Tier 2，按 `B1` → `E1` → `D1` 的顺序（B1 的结论影响正文表述最大）。
6. `F6` 补图 —— 优先级等同 P0，但不占算力，随时可做。
7. Tier 3 视剩余时间决定。

---

## 9. 报告纪律

- 每个实验跑完立刻写 `NOTES.md`，回答三个问题：**(1) 结果是什么 (2) 是否支持论文原有主张 (3) 如果不支持，正文该怎么改。**
- 出现负面结果不要重跑到好看为止。把它写出来 —— A1 的 oracle gap、A2 的 ESCI 加权持平、B1 可能的结论，这三处如果自己主动披露并给出正确解读，是加分项；被审稿人算出来则是致命项。
- 所有表格同时产出 `.csv`（机器可读）和 `.md`（可直接贴 LaTeX 前的草稿）。
