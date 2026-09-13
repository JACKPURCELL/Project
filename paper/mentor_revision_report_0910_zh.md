# Mentor 意见修改对照报告

修改文件：`paper/main.tex`。已通读正文与附录，保留原文先交代实验设置、再报告结果、最后解释机制的叙述顺序。实验数值未重算或替换，没有新增实验；新增的比例来自现有表格数值。同步更新编译版 `paper/main.pdf`。

## 1. 单个 embedding 的能力不应写成绝对不可能

**原句**

> a single embedding point cannot simultaneously reach multiple intent regions

**修改后，Introduction**

> A single query embedding must compromise between sufficiently separated intent regions, potentially favoring one intent at the expense of others.

**理由与关联修改**

将无条件的 cannot 改为 sufficiently separated 条件下的 compromise。同步调整 abstract、Introduction、贡献列表、Figure 1 caption、Beauty/MIND 结果解释、Per-Intent Behavior 和 Conclusion，删除“无论怎么改写都无效”“按构造保证每个 intent 都能到达自身区域”等过强推论。Figure 1 的内嵌示意图保留，图注已更新。

## 2. 提前强调 intent structure 与 path multiplicity 的区别

**原句**

> The central finding is that the gain comes from intent structure, not bare path multiplicity:

**修改后，Abstract 前三句**

> Retrieval-based recommendation typically commits one query to one retrieval pass, but a user's demand at any moment can span several competing intents. Issuing several queries offers a natural remedy, but raises a central question: does the gain come from intent structure or merely from more retrieval paths? Our central finding is that explicit intent structure contributes beyond path multiplicity: on Amazon Beauty's full catalog of $43{,}982$ products, a compute-matched multi-query policy without intent labels reaches NDCG@10 of $0.0200$, compared with $0.0361$ for label-free \sys.

**理由与关联修改**

采用 Xiaoyu 建议的顺序：单查询问题、自然的多查询方案、真正需要回答的研究问题、核心实验发现，随后介绍方法。Introduction 第二段也提前给出这一问题及数值证据，贡献列表、消融分析、附录和 Conclusion 保持一致。

没有直接使用建议中的“recovers only about half of Intent-Q's margin”：0.0200 / 0.0362 约为 55.2%，这是总分比例，不能当成相对 single-query 的增益恢复比例。主线采用 label-free Intent-Q 的 0.0361 与 MQ-RL 的 0.0200，前者高约 81%。原摘要的“baseline trails by 81%”也改为正确的分母方向。

同时保留数据支持的边界：MIND 的 Multiplicity 为 0.454，接近 label-free Intent-Q 的 0.4596，不能泛称所有数据集的增益都由 intent structure 主导。控制实验支持显式 intent conditioning 与 per-intent reward routing 的整体价值，尚未单独隔离 intent 名称与 reward routing 各自的贡献。

## 3. 明确 intent 标签是学习得到还是人工设计

**原句**

> Intent labels are constructed offline from observed behavior.

**修改后，Offline intent construction and inference**

> Intent categories and labeling rules are hand-designed, rather than learned by an intent-discovery model or assigned manually to individual examples. Labels are generated automatically by applying these rules offline to observed clicks or purchases and item metadata.

**理由与关联修改**

区分三个环节：类别和规则由人工设计；样本标签由规则自动生成；policy 学习 intent-conditioned query generation，taxonomy 和 rules 固定。说明观测 target 用于形成监督，query context 使用事件发生前的信息。Introduction 和 Conclusion 同步澄清，避免 reviewers 误以为存在未介绍的 intent discovery 模型或逐条人工标注流程。

核对依据包括 `src/prepare_amazon_multi_intent_data.py` 中固定的四类 intent、阈值、行为判定规则，以及 `src/mind_candidate_aware_intent_prompt.py` 中固定的 intent 定义。

## 4. 给 best single query embedding 补充优化目标

**原句**

> The best single query embedding is

**修改后，Proposition 1**

> Among all unit embeddings, the query embedding maximizing weighted similarity to the intent centers is

随后给出显式目标：

```tex
z^{\star} = \mathop{\arg\max}_{z\in\mathbb{S}^{d-1}} \sum_j w_j\langle z,u_j\rangle
= \frac{\bar{u}}{\|\bar{u}\|}.
```

**理由与关联修改**

将 best 限定为单位球面上、对 intent centers 的加权相似度最优，不再暗示任意检索指标下的普适最优。增加非零加权中心假设与简短证明；说明加权中心为零时所有单位向量在该目标下并列。单独指出文本编码器可实现的 embedding 只是约束后的可达集合，不能保证生成文本恰好达到每个理想中心。

## 5. 删除 similarity deficit 直接推出 rank loss 的推论

**原句**

> a deficit in similarity is a loss of rank that no rewrite of a single query removes

**修改后，Proposition 1 后的解释**

> Nor does a similarity deficit alone imply a rank loss: Equation~\ref{eq:rank} depends on the target's score relative to every competing catalog item, all of which can change with the query.

**理由与关联修改**

保留几何命题作为方法动机，把实际排名收益交给实验检验。同步删除“intent 越远，Beauty 的收益必然更大”等未经该命题证明的推断。

附录 Lane Geometry 也进行了关联修正：Beauty 的 query cosine distance 增大，但 top-10 Jaccard 同时从 0.130 增至 0.235。因此 query 向量更分散不等价于检索列表重叠更少，也不等价于跨用户 catalog coverage 的变化。这三个测量现在明确区分。

## 6. 将 catalog coverage 结果提升到正文并联系多意图动机

**原句，原附录 Catalog Coverage and Popularity**

> Decomposition widens catalog coverage and flattens the exposure distribution without shifting popularity

**调整位置与修改后关键句**

整个小节和原表移至 Experiments，位于 Serving Without Intent Labels 之后，新增 `sec:coverage` 标签并保留旧标签兼容引用。按 Setup、Results 展开：

> Under the same top-10 budget, the system reaches more items and distributes exposure more evenly among returned items.

> Mean popularity percentile changes only from $0.904$ to $0.907$, so the broader exposure is accompanied by a small change in this popularity measure.

**结果与实验口径**

| 指标 | Base single query | Intent-Q |
|---|---:|---:|
| Distinct returned items | 9,981 | 11,478 |
| Catalog coverage | 22.69% | 26.10% |
| Exposure Gini | 0.416 | 0.340 |
| Category entropy | 6.07 bits | 6.47 bits |
| Mean popularity percentile | 0.904 | 0.907 |

核对 `results/rebuttal/G_gating_diversity/amazon/table.md` 和 `scripts/rebuttal/g_group.py` 后，补充了原稿省略的口径：2,048 个 evaluation rows、两边均取最终 top-10、Intent-Q 使用 RRF 且 k=60、baseline 是 base single-query，Gini 只在至少被返回一次的 items 上计算。这不是主表 trained single-query 的 exposure 实验，也不能直接归为 round-robin 的结果。

原来的 popularity “identical” 不符合 0.904 与 0.907 的数值，改为接近且仅有小幅变化，不声称统计等价。保留 MIND 未呈现相同 coverage 和 concentration 改善的范围限制；coverage 本身也不证明所有新增 items 都对各 intent 相关。Abstract、Introduction、贡献列表和 Conclusion 均加入该结果，形成 held-out-target accuracy 之外的补充证据。

## 关联校正与写作约束

- 修正 Serving Without Intent Labels 段落中 Beauty 的绝对增益为 +0.0157，与对应表格一致。
- 区分 round-robin 与 score-normalized fusion：MIND 的 round-robin 为 0.4596，oracle 为 0.4758，不能声称 round-robin 在两项主任务上都匹配 oracle。
- 结果数字从括号移入句子，包括 transfer、fusion、复现波动和 dataset statistics；表格百分比宏改为逗号分隔，不再用括号报告百分比结果。
- 正文和附录无 em dash；表格缺失值改为 n/a。保留正常的复合词连字符、数值范围符号、公式括号、定义说明和引用括号。
- 未改动实验脚本、数据与既有表格实验数值。

## 验证

使用 `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` 编译，生成更新后的 PDF。检查 LaTeX 引用、重复标签、差异空白和 em dash。最终无未定义引用或重复标签；排版日志仍有浮动体提示、underfull 提示，以及 case-study 表格两处 1.3806pt 的轻微 overfull。

## 9 月 11 日补充：主图与文字同步

用户负责修改 `figs/overview.pdf`，本轮修改 caption 和相关文字，未改图文件。

| 位置 | 本轮调整 |
|---|---|
| Figure 1 caption | 将 labeled intent 改为 rule-derived intent，说明人工规则从观测行为产生标签；未激活 lane 排除出更新；round-robin 用于需要单列表的 serving，删除仅用于 baseline comparison 的限制。 |
| GRPO training | 明确其他 lanes 不计算 reward、不参与该行更新，也不作为负例。 |
| Offline intent construction and inference | 定义 label-free 为不使用 observed-intent annotation；固定 intent 名称和描述仍进入 query prompts。 |
| Abstract、Introduction、Beauty 设置和 Conclusion | 同步上述推理标签含义及预定义 intent conditioning。 |
| Serving 主文及表注、2014 Amazon 表注、Fusion Strategies 附录 | 删除“no intent label is read anywhere”等容易误解的表述，明确未读取的是观测事件对应的意图标注。 |

本轮在临时输出目录完成 LaTeX 编译并更新 `paper/main.pdf`，无未定义引用。图内文字由用户后续修改，因此当前编译版仍包含现有图文件。

## 后续调整：coverage 实验移回附录

按用户最新要求，将 Catalog Coverage and Popularity 小节及表格移回附录 Serving 部分，保留实验口径说明和数值。删除 abstract、Introduction 独立段落、贡献列表及 Conclusion 中对 coverage 的突出强调，正文 serving 段落仅留一句附录索引。相关引用统一指向 `app:g5`。

这一实验用于补充描述返回列表的覆盖面与曝光分布，但使用 base single-query 对照及 RRF 融合，且未独立控制 intent structure，因此不承担论文核心因果论证。此前按 mentor 建议提升至正文的安排，以本次用户要求为准。修改后编译通过。

## 最新调整：正文保留紧凑的 coverage 结果

按用户最新要求，将小节与表格放回正文，位置在 Serving Without Intent Labels 之后。叙述压缩为一个约 70 词的段落，报告 coverage 和 Gini 的变化及相近的 mean popularity，保留 MIND 的范围限制，不深入展开解释。表注集中说明 2,048 行、固定 top-10、base single-query 对照、RRF k=60，以及 coverage、Gini、entropy 和 popularity 的定义。引言恢复一句与多意图动机的联系，摘要和贡献列表不重复强调。表中数值不变，引用更新为 `sec:coverage`。编译通过，coverage 表格没有溢出警告。

## 正文 caption 精简

检查正文全部图表 caption，保留已精简的 Figure 1 和简短的 transfer caption，其余七处调整为适量的读表说明。Beauty、MIND 和 multiplicity 表删除正文已说明的生成、训练细节，同时保留 oracle routing 与 fused-list evaluation 的区别；serving 表保留列定义、外部基线来源和协议差异；coverage 表压缩措辞但保留指标定义及 RRF 口径；reward 表明确最后两列为目标进入相应 top-k 的比例。Intent distribution caption 删除与表中合计 100% 不符的“shares sum to more than 100%”，保留每条命中规则产生一行的说明。

常规 caption 总词数从约 379 缩减至 239，未修改附录 caption 或实验数值。编译通过，无未定义引用或新增表格溢出。

## 篇幅压缩：保留全部正文实验

按用户确认的方案，压缩 Introduction 中重复 Related Work 的背景段；将 Per-Intent Behavior 两段合并，保留 query distance、42% 长度变化及附录引用，删除已在 Beauty/MIND 段落说明的重复案例；Conclusion 保留核心发现、任务差异、迁移边界和未来方向，删除流程复述。

编译后 Conclusion 已在第 9 页结束，无需移动 Reward Composition 实验。所有表格和实验数值保留，附录未改。第 10 页从尚未填写的 AI use statement、Reproducibility statement 标题及参考文献开始；这些声明未来补写后的篇幅需要再检查。

## 恢复部分叙述

按用户要求，在前一轮删去约 405 词的基础上恢复约 205 词，主要补回两条相关工作路线的定位、per-intent 行为与一个具体例子，以及结论中的方法总结和关键对照结果。仍比压缩前少约 200 词。实验与表格未移动。编译通过；恢复后结论回到第 10 页上部。
