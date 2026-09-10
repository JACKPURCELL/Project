# Intent-Q 实验总结

## 研究问题与写作路线

论文 intro（line 58）定义了三个 RQ，贯穿所有实验：

| RQ | 问题 | 主要证据 | 辅助证据 |
|---|---|---|---|
| RQ1: 稀释瓶颈 | 结构性稀释是否真的卡住了单 query 检索？per-intent 分解能否克服？ | Table 2 (Beauty, 4.1), Table 3 (MIND, 4.2) | Table 4 (迁移, 4.3), Table 6 左 (结构 vs 多路, 5.2), Table 7 (奖励, 5.3), A.3 Per-Lane Reachability, B.1 2014 Amazon, B.2 Rec-R1, B.3 Steam, B.4 Cross-Retriever |
| RQ2: 无标签部署 | per-intent 列表能否在没有 intent label 和调参 combiner 的情况下合并为可部署的排序？ | Table 5 (Label-free, 4.4) | Table 6 右 (zero-shot label 价值), C.1 Fusion 策略, C.2 延迟, C.3 Lane 选择, C.4 覆盖率 |
| RQ3: 结构 vs 多路 | 增益来自显式 intent 结构还是仅仅多几条检索路径？ | Table 6 (结构 vs 多路, 5.2), Table 2/3 MQ-RL 行 | A.2 Lane Geometry (embedding 分离), A.3 Per-Lane Reachability, Section 5.1 (Per-Intent 行为) |

**写作逻辑：**
- Section 4 回答 RQ1（4.1 Beauty, 4.2 MIND, 4.3 迁移）然后 RQ2（4.4 Label-free）
- Section 5 先做分析（5.1 Per-Intent 行为）再回答 RQ3（5.2 结构 vs 多路，即 central finding）然后考察奖励（5.3）
- Appendix A 深化机制理解（几何、可达性）
- Appendix B 外部对比与鲁棒性（GLoSS、Rec-R1、Steam、跨 retriever、历史长度、联合训练）
- Appendix C 部署实务（融合策略、延迟、lane 选择、覆盖率）

---

## 正文

| 表格 | 章节 | 做了什么 | 为什么做 | 结果 | RQ |
|---|---|---|---|---|---|
| Table 1 (Intent 分布) | 3.2 | Beauty/MIND 4-intent 分布 | Intent 设计合理，分布不均匀 | Beauty: Brand 42%, Compl 14%; MIND: Person 56% | 背景 |
| Table 2 (主表) | 4.1 | Beauty per-intent N@10 + 4 个复现数据集 | 分解是否比单 query 好 | N@10 4 倍+, Compl 7 倍增益; 6 个数据集全正 | 稀释瓶颈 |
| Table 3 (MIND) | 4.2 | MIND per-intent N@10 | 新闻推荐是否也存在稀释 | Exploratory +41% (0.317->0.447)，最大增益 | 稀释瓶颈 |
| Table 4 (迁移) | 4.3 | Beauty 训练的 policy 直接用到其他 Amazon 类目 | 目标数据集是否需要重新训练 | Clothing/Sports 可迁移; Video Games 不行 | 稀释瓶颈 |
| Table 5 (Label-free) | 4.4 | 去掉 intent label，round-robin 融合 | 部署时能否不用 intent label | 6 个数据集全正; round-robin 约等于 oracle-routed | 无标签部署 |
| Table 6 (结构 vs 多路) | 5.2 | 左: trained 多路 vs 分解; 右: zero-shot 有标签 vs 无标签 | 增益来自 intent 结构还是 bare path 数量 | Trained: bare paths 只恢复一小部分; Zero-shot: MIND 标签有帮助, Beauty 无差 | 结构 vs 多路 |
| Table 7 (奖励) | 5.3 | Pure NDCG vs NDCG + global-rank 奖励 | Global-rank 奖励有没有用 | 有用但不是决定性因素 | 稀释瓶颈 |

## Appendix A: 消融与控制

| 表格 | 章节 | 做了什么 | 为什么做 | 结果 | RQ |
|---|---|---|---|---|---|
| (引 Table 6) | A.1 | 扩展 Table 6 的分析 | 补充多路 vs 分解的细节 | 同 Table 6 结论; temperature sampling 产生不同 query | 稀释瓶颈 |
| Lane Geometry | A.2 | 训练前后 lane embedding cosine distance、Jaccard overlap、query 格式 | 训练是否让 intent 在 embedding space 分开 | Distance 增大; Beauty 学到 catalog field layout (73.9%) | 结构 vs 多路 |
| Per-Lane Reachability | A.3 | gold lane 里 target 的 median rank 变化 | 训练怎么帮助弱 intent | Compl: 4740->1297; Brand: 5073->1445 | 稀释瓶颈 + 结构 vs 多路 |

## Appendix B: 泛化证据

| 表格 | 章节 | 做了什么 | 为什么做 | 结果 | RQ |
|---|---|---|---|---|---|
| 2014 Amazon | B.1 | 跟 GLoSS 等 LLM baseline 比（2014 release） | 跟同 paradigm SOTA 比怎么样 | 打赢 GLoSS-3B 全 6 个指标, 接近 GLoSS-8B | 稀释瓶颈 |
| Rec-R1 | B.2 | 跟 Rec-R1 在 3 种 serving protocol 下比 | 跟 RL retrieval SOTA 比怎么样 | 3 种 protocol 都赢 | 稀释瓶颈 |
| Steam vs Published | B.3 | 跟 BERT4Rec 等 published baseline 比 | 非 Amazon 领域能否打赢传统方法 | 1.7x BERT4Rec | 稀释瓶颈 |
| Cross-Retriever | B.4 | 同一组 query 换 4 个 retriever 重新编码 | 增益在 query 还是在 retriever | Margin 全部保持; 110M bge 约等于 4B Qwen3 | 稀释瓶颈 |
| History Length | B.5 | 不同历史长度下的分解 margin | 哪些用户受益最大 | Beauty 短历史增益最大; MIND 无单调趋势 | 稀释瓶颈 |
| Joint Training | B.6 | 混合训练 vs 单数据集训练 | 训练数据来源重要吗 | 4 种 regime 结果一样 | 稀释瓶颈 |

## Appendix C: 部署

| 表格 | 章节 | 做了什么 | 为什么做 | 结果 | RQ |
|---|---|---|---|---|---|
| Fusion 策略 | C.1 | 对比 6 种融合方法 | Round-robin 够不够好 | Score-norm 最好; round-robin 约等于 oracle | 无标签部署 |
| 推理延迟 | C.2 | 逐阶段 latency profiling | 并行跑 4 lane 增加多少延迟 | 1.24x 单 query | 无标签部署 |
| Lane 选择 | C.3 | 只跑 k 个 lane 保留多少性能 | 能不能省掉一半 lane | 2 lanes 保留 103% | 无标签部署 |
| 覆盖率 | C.4 | Coverage / Gini / popularity 分析 | 分解是否带来 diversity 好处 | Coverage 22.7->26.1%, Gini 0.416->0.340 | 无标签部署 |
