# INTENT-Q：零新增实验的表达改进方案

前提：所有实验结果保持不变，不跑新的训练。可用手段只有三类——**删减过度声明**、**重新组织已有数据**、**主动披露并给出解释**。

---

## 1. 纯删减：不花任何代价就能移走的攻击面

这一节的每一条都是"删掉或改软一句话"，但每一条都对应审稿人清单上的一个 bullet。合起来能显著改变第一印象。

| 位置 | 现状 | 改成 |
|---|---|---|
| Table 5 | Steam "+340% over SOTA" | **删除该单元格**。Table 15 自己写明该基线是 281k users / 13k items，本文是 459k / 15k，不是同一份数据。留着它，审稿人会用它来质疑其余所有对外比较。 |
| Table 5 列名 | "SOTA" | "External reference (protocol differs)"，并在 caption 末尾一句话点明三处协议差异 |
| Table 5 | Beauty 对 Rec-R1 "+6%"（0.0361 vs 0.034） | 改成"与 Rec-R1 的公开数字处于同一水平（协议不同）"。绝对差 0.0021，与 §D.1 自报的 ±0.001 噪声同量级，坚持说"+6%"等于自己拆自己 §D.1 的台 |
| §B.1 正文 | "clears GLoSS-3B on all six numbers" | "matches or exceeds GLoSS-3B on all six numbers, with the Beauty N@5 difference (0.0006) inside our measurement noise"。同时取消 Beauty N@5 那格的加粗 |
| Table 2 | "Δ over MQ-RL +0.0162, 81%"（oracle 对 fused） | 改成 label-free 对 label-free：0.0361 vs 0.0200。数值几乎不变，但比较变得合法 |
| 摘要 | "the Exploratory intent gains 41%" | 补上限定："under oracle routing"，并在同句给出 MIND 的 label-free 聚合增益。单报 41% 而聚合只有 +5%，是最容易被抓的一处 |
| Table 16 正文 | "+348%" 等大百分比 | 加一句："the large relative margins under bge-base and e5 reflect the collapse of the single-query baseline (0.0077, below no-generation's 0.0159) rather than a gain in INTENT-Q" |
| 全文 | Δ 措辞标准不一 | 定一条线（建议 ±0.002 内为平局）写进 §D.1，然后**全文统一执行**。现在 Table 4 的 −0.0008 叫 "tie"、Table 5 的 +0.0021 叫优势，这种不一致会让审稿人怀疑所有 Δ 都是挑着说的 |

**空白章节必须填：** AI USE STATEMENT 和 REPRODUCIBILITY STATEMENT 现在是空的。这是最廉价的减分项。

**补引用：** RRF（Cormack et al., 2009）在用但没引。相关工作补两条线——查询改写/扩展（HyDE、query2doc）与结果多样化（MMR、xQuAD），后者与 §4.5 的覆盖率/Gini 分析直接相关，缺席会显得对文献不熟。

**核对：** Table 2 "the same, trained" 行 Beauty 列 N@10 = N@100 = 0.0204。单正例设定下 NDCG@100 ≥ NDCG@10 必然成立，这是笔误（且可能已传播到 Table 5 的 Single 列）。Table 10 的 Brand-loyalty 行缺 p25 / p75 / top-100 三列——这些数值应该在已有日志里，补进去。Table 21 标明 "Single query" 是 base 还是 trained。

---

## 2. 把 Beauty 的 oracle ≈ fused 从"可疑"变成"机制"

这是全文最容易被质疑的一个数字（0.0362 → 0.0361 几乎零损失，而 Clothing 是 0.0406 → 0.0195）。既然结果是对的，那就**必须在正文解释它**，否则每个审稿人都会独立地把它当成 bug。

解释不需要新实验，只需要写出 round-robin 的位置映射。建议在 §4.4 加一段：

> Round-robin's position map is deterministic: an item at rank $r$ in lane $j$ lands at final position $m(r-1)+j$, so at $m=4$ only targets at $r \le 2$ survive a top-10 cutoff. The cost of fusion is therefore governed by the shape of the within-lane rank distribution, not by the number of lanes. On Beauty the rows that contribute to NDCG@10 concentrate at $r=1$: against 43,982 items, a query naming a brand and a product type either places the target first or misses it by thousands of positions, and the intermediate region is thinly populated. Round-robin consequently costs almost nothing (0.0362 oracle-routed against 0.0361 fused). On Clothing and Sports the same distribution is flatter and the same rule costs roughly half the score. The same mechanism explains the multiplicity arm of Table 7, where fusing four samples from the single-query policy halves its score: those lists place the target in the mid-ranks, exactly where interleaving is expensive.

三个收益：

1. 异常数字变成被解释的现象；
2. **顺手解释了 Table 7 的 multiplicity arm 为什么会腰斩**（0.0204 → 0.0101），那也是一个目前无人解释的可疑数字；
3. 给出了一个可迁移的判断规则（融合损失由 rank 分布形状决定），这是正面贡献。

**写之前请从已有日志确认 Beauty 的 rank 分布确实集中在 $r=1$**——这只是重读已保存的检索结果，不是新实验。如果分布不是这样，就换成实际的形状来叙述，结论框架不变。如果能画一张六数据集的 $r \in \{1..10\}$ 直方图，这段的说服力会翻倍，而且成本仍是零。

同理，**Steam 的三个数字（0.4574 / 0.2902 / 0.1835）必须在附录里用一张表对齐**：注明各自是 oracle-routed / label-free 子集 / label-free 全量 459k，以及评测行数。现在它们散在三张表里，读者只会看到互相矛盾。

---

## 3. A/B 消融训不了，但你们已经有它的一半证据

### 3.1 Table 7 的 zero-shot 两列就是"意图名称"的纯消融

这是目前被严重浪费的一组数据。`Labeled` 与 `Unlabeled` 两列：同一个 base model、同样 $m$ 条路径、同样的评测，**唯一差别是 prompt 里有没有意图名，而且完全没有训练、没有 reward 路由**。这正是隔离"意图语义"这一个成分的理想设计。

现有数字：

| | Labeled | Unlabeled | 名称单独的贡献 |
|---|---|---|---|
| Beauty | 0.0206 | 0.0186 | +0.0020 |
| MIND | 0.436 | 0.415 | +0.021 |

可以据此直接论证（不需要任何新实验）：

> Beauty 上 label-free INTENT-Q 相对 MQ-RL 的总增益是 +0.0161，而意图名称在零样本条件下单独只值 +0.0020。**因此在 Beauty 上，名称不足以解释这个增益**，绝大部分必须来自训练期的 per-intent reward 路由。MIND 上情况相反：名称单独就值 +0.021，而 label-free INTENT-Q 相对 MQ-RL 的总增益是 +0.051，名称占了可观比例。

这把论文当前的"we do not separate the contributions of the intent names and the reward routing"从一句认输，改写成一个**有方向性的结论**：两个成分的相对重要性随任务而变，而且变化方向与第 4 节的框架一致（大目录靠 reward 路由，小候选池靠语义先验）。

建议把 Table 7 的 zero-shot 两列从"顺带一提"提升为 §5.2 的一个独立小节，配上上面这段推理。

### 3.2 把"训不了"写成方法论陈述，而不是留白

审稿人不会因为某个消融跑不了而拒稿，但会因为**该做的消融凭空消失、且无解释**而拒稿。所以要主动写出来。两个方向都有合法的理由可写：

- **去掉意图名但保留 per-lane 路由：** 此时 $m$ 条 prompt 除了一个 index token 之外完全相同，初始化时 $m$ 条 lane 的策略近乎一致，路由后的 reward 无法打破这种对称性；lane identity 只能从 index embedding 获得，梯度信号过弱，训练退化为一个噪声更大的单 query 目标。这是一个可以直接写进论文的、关于**意图语义提供初始化时对称性破缺**的观察，本身有信息量。
- **保留意图名但用融合 reward：** 这个臂在算法上会塌缩成"MQ-RL + prompt 里加意图名"——因为融合 reward 只能给 $m$ 条 lane 分配同一个 advantage，credit assignment 与 MQ-RL 完全一致。而 prompt 的独立效应**已经被 §3.1 的零样本对照测过了**。所以这个臂不是缺失，而是被两个已有臂夹住了。

把这两段写进 §5.2 或 Limitations，问题就从"缺实验"变成"设计空间已被现有臂覆盖，剩余不可分部分已说明原因"。

### 3.3 同时要说清 MQ-RL 的 reward 分配

正文没写 MQ-RL 的 reward 怎么分到 4 条无标签 query 上（best-of-4 / 平均 / 融合排名）。这是一个必答项——如果是融合排名，它的 credit assignment 天然弱于 INTENT-Q，构成一个独立于"意图结构"的混杂因素。**主动写出来并承认它**，比被问出来好得多。措辞可以是："this difference in credit assignment is intrinsic to the label-free setting rather than an artifact of our implementation: without a label there is no principled way to route reward to a specific lane."

---

## 4. 改摘要和引言：把 MIND 从"需要辩解"改成"证据"

现在 MIND 在文中的位置很尴尬——multiplicity 0.454 逼近 label-free INTENT-Q 的 0.4596，Sonnet 零样本 0.467 也几乎追平 0.476。这被写成了一个需要打补丁的例外。

但论文里散落着一组完全一致的证据，指向同一个机制：

| 证据 | 位置 | 说明 |
|---|---|---|
| MIND 候选池约 23–36 篇，目标已在顶部附近，per-lane 可达性测量"nearly flat" | §A.3 | 没有 headroom |
| Beauty 全目录 43,982，训练把 Complementary 中位排名 4,740 → 1,297，top-100 占比 4.3% → 18.2% | Table 10 | headroom 巨大 |
| Amazon 各品类增益从 N@10 到 Recall@100 放大 2–4 倍 | §D.2 | 分解先扩大可达集，训练再在其中排序 |
| Steam 跨 cutoff 增益持平，归因于 206 字符的短文档 | §D.2 | 可达性受限 |
| Beauty 增益随历史长度单调下降 | Table 17 | 历史越短、单 query 越难覆盖 |
| multiplicity 在 MIND 够用、在 Beauty 不够用 | Table 7 | 与前几行同向 |

把它们串成一句话：**分解买的是可达性，所以它只在可达性构成瓶颈时付费。**

这个改写不需要任何新数字，但效果很大：

- MIND 不再是例外，而是机制的第二个数据点（阴性对照）；
- Sonnet 零样本在 MIND 上追平也不再尴尬——在没有可达性瓶颈的重排任务上，模型规模本来就是主导因素，这正是框架的预测；
- 论文从"我们的方法赢了"升级为"我们给出了一条判断何时该用的规则"，后者的贡献层级更高，也更难被"增益不大"这类意见击倒。

### 摘要改写草稿

> Retrieval-based recommendation typically commits one query to one retrieval pass, but a user's demand at any moment can span several competing intents. Issuing several queries is a natural remedy, and raises the question of what explicit intent structure adds beyond the number of retrieval paths. We find the answer is governed by how much retrieval headroom a task leaves. INTENT-Q generates a separate text query and retrieval per predefined intent through a frozen dense encoder; a single ≤4B policy is trained with GRPO using per-intent retrieval rewards and a global-rank signal. On Amazon Beauty's full catalog of 43,982 products, where targets sit deep in the ranking and headroom is large, a compute-matched multi-query policy without intent labels reaches NDCG@10 of 0.0200 against 0.0361 for label-free INTENT-Q, and per-lane analysis shows training lifts the weakest intent's median target rank from 4,740 to 1,297. On MIND, whose impression pools hold roughly two dozen candidates and leave almost no headroom, path multiplicity alone recovers most of the aggregate benefit (0.454 against 0.4596), while the Exploratory lane — the one direction that conflicts with click history — still gains 41% over the trained single-query baseline under oracle routing. At serving time, parameter-free round-robin requires no annotation of the request's active intent, and costs 0.0001 NDCG against oracle routing on Beauty. The pipeline replicates on four further datasets and transfers across related catalogs without retraining.

要点：把条件放在最前面，把 MIND 的弱结果自己说出来并给出原因，同时保留 Beauty 的强数字。

### 正文重排

- **§A.3 可达性分析移入正文**（作为新的 §4.5 或并入 §5.1）。它是机制证据，放在附录是浪费。同时把 §D.2 的 recall 表也提上来或至少在正文引用其"2–4 倍放大"的结论。
- 腾出的空间从 Proposition 1 那里拿（见第 5 节）。
- 如果还有版面，加一张**六数据集散点图**：横轴用 base 模型下目标的中位排名（headroom 代理量），纵轴用分解增益。所有数值都已存在，只是重新作图。这会是全文最有说服力的一张图，成本为零。

---

## 5. Proposition 1：降格

命题是 Cauchy–Schwarz 的一行推论，优化的目标函数不是检索目标，而且你们在命题后自己就承认了"a similarity deficit alone does not imply a rank loss"。它现在占着一个 Proposition 的排版位置，等于主动邀请审稿人来攻击理论强度。

**建议改成 "Observation 1"，或直接写成正文的一个段落，不占定理环境。** 贡献列表第一条相应从"A geometric argument in Proposition 1..."改成实证性的表述。

同时补一句预算对齐的说明（现在是一个未被提及的漏洞）：命题比较的是 1 个 embedding 与 $m$ 个 embedding，但后者返回至多 $mk$ 个物品。加一句 "the comparison in Proposition 1 is not budget-matched; we treat it as motivation rather than as an argument about ranking quality at a fixed return size" 就够了。承认一个小漏洞的成本远低于被指出的成本。

如果不想降格，至少把"这是动机、不是理论贡献"写得更醒目——现在的免责声明藏在证明之后的段落里，读者未必读到。

---

## 6. 主动披露清单：五段话，换掉五条 weakness

以下每一条都是"加一小段坦白"，换取审稿人不把它写成缺陷。

**(1) oracle routing 的标签泄漏。** 规则用了 ground truth 反推——Brand-loyalty 的定义就是"目标品牌出现在历史中"。所以 Beauty 上 Brand-loyalty 高达 0.0908，相当一部分反映的是标签信息量而非"该意图更容易"。

> 在 §4.1 加一段明说这一点，并把 "domain-specific intents expose signals a generic taxonomy misses" 这句改软或删掉（它正好是被这个泄漏混杂的那句）。同时**把摘要和结论里的所有数字统一换成 label-free 的**，把 oracle-routed 重新定位为"diagnostic upper bound"。

**(2) 预算对齐的重排基线缺席。** 跑不了就写进 Limitations，并框定为正交而非缺失：

> "We do not compare against retrieving top-$mk$ with a single query and re-ranking with a cross-encoder. That design trades generation cost for re-ranking cost and is compatible with decomposition rather than an alternative to it: each lane's list could itself be re-ranked. Our question is whether the retrieval direction should be decomposed, which is orthogonal to how a fixed candidate set is ordered."

**(3) Sonnet 零样本。** MIND 上 0.467 vs INTENT-Q label-free 0.4596 —— 不训练的大模型基本追平整条流水线。与其让审稿人发现，不如主动讨论，并且答案正好支持第 4 节的框架：小候选池的重排任务里模型规模主导，全目录检索里可达性主导。Beauty 上 Sonnet 的 0.0191 远低于 INTENT-Q 的 0.0361，这个对比本身就是框架的有力证据——**现在它被埋在一句话里，应该提出来讲。**

**(4) 延迟与成本。** 1.24× 是 batch size 1 下的并发延迟；生产负载下吞吐大致除以 4、GPU 成本 4×。补一句吞吐维度的说明。审稿人不会因为成本 4× 拒稿，但会因为只报延迟不报吞吐而怀疑其他地方也在挑数字。

**(5) 意图分类法的人力成本 + §A.2 的反直觉结果。**
- Beauty 用 Complementary/Brand-loyalty 替换了"缺乏独立行为信号"的 Exploratory，而 §4.3 又强调四个复现数据集规则 "byte-identical"。这两处叙述有张力，承认手工设计意图集属于方法开销即可。
- §A.2 中训练后 lane query 距离仅微增（Beauty 0.4307 → 0.4375，很可能在噪声内）而列表 Jaccard 重叠反而从 0.130 升到 0.235。这与"独立检索方向"的叙事张力不小，目前只有一句带过。**展开成一小段更安全**，而且可以给出一个正面解读：lane 的价值可能主要在于**排序**（把目标在自己 lane 内推到 $r=1$）而非**覆盖**——这恰好与第 2 节的 rank 分布解释、以及第 4 节的可达性框架都自洽。三处证据合流，反而成了论文的一个亮点。

---

## 7. 加一张协议索引表（纯整理）

在附录加一张表，把**全文每一个报告的数字**映射到它的协议：oracle-routed / label-free round-robin / label-free score-norm、评测集行数、cutoff、数据集版本。

这张表零成本，但有两个作用：一是从根上防止"Steam 三个数字互相矛盾"这类问题再次出现；二是它本身就是严谨性的信号，审稿人看到会降低对其他数字的怀疑度。

同时在 §D.1 补上**各数据集的评测行数**。Beauty 看起来只有 2,048 行，在 NDCG@10 ≈ 0.036 下 top-10 命中只有百余条，这个规模迟早会被问到——自己先说，并把 ±0.002 的平局线与之挂钩。

---

## 8. 执行顺序

| 优先级 | 任务 | 工作量 |
|---|---|---|
| 1 | 第 1 节全部删减 + 空章节 + 补引用 + 笔误核对 | 1 天 |
| 2 | 第 2 节：写出 round-robin 位置映射的解释（并从日志确认 rank 分布） | 半天 |
| 3 | 第 6 节五段主动披露 | 半天 |
| 4 | 第 3 节：把 Table 7 zero-shot 两列重构成意图名称消融 + 说明为何 A/B 训不了 | 1 天 |
| 5 | 第 4 节：摘要/引言/结论重写，§A.3 移入正文 | 2–3 天 |
| 6 | 第 5 节 Proposition 降格 + 第 7 节协议索引表 | 半天 |
| 7 | headroom 散点图（若有版面） | 半天 |

约一周。**如果只能做两件事：第 1 节（删减）和第 4 节（重构框架）。** 前者移走最多的攻击点，后者把论文最大的软肋（MIND 增益不足）变成论文的核心发现。

---

## 附：一句话总结这次改写的逻辑

现在的论文在论证"我们的方法更好"，而数据只支持"我们的方法在某些条件下更好，且我们知道是什么条件"。**后一个主张更弱，却更难被驳倒，而且贡献层级更高。** 把论文改成后者，大部分 weakness 会自动消失——不是因为被藏起来了，而是因为它们不再与主张冲突。
