# 进展汇报：6/30 之后的实验

> 本文只记录与当前结论直接相关、且 retrieval protocol 基本可比较的实验。早期使用不同 retriever 或自定义 candidate pool 的结果不再展开。

## 1. 对齐 Rec-R1：Lucene BM25 与原始 retrieval reward

**一句话结论：** 对齐 Rec-R1 的核心 sequential recommendation 设置后，原始 NDCG reward 能产生局部提升，但不能稳定上升。

**做了什么：** 使用 Amazon Beauty，按论文规模重建 train / validation / test 96,778 / 3,538 / 1,538，global item pool 为 43,982，每个样本输入最近 10 个正反馈商品，target 是下一个正反馈商品。任务保持为：

~~~text
purchase history -> one internal query -> Pyserini/Lucene BM25 -> next item
~~~

Policy 不输出 item ID，也不看 target。训练直接使用 frozen retriever 返回的 NDCG reward，并报告 Recall/NDCG@10、@50。为减少全零 rollout group，训练 reward 的检索深度扩到 NDCG@1000；评估仍使用 @10 / @50。

| 实验 | Step 0 NDCG@50 | Best NDCG@50 | Best step | Final NDCG@50 | Best Recall@50 | Final Recall@50 | Parse success（start → final） |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lucene metadata + 原始 prompt | 0.00488 | 0.01643 | 150 | 0.00768 | 0.05633 | 0.02378 | 0.452 → 0.958 |
| Lucene metadata + concise prompt | **0.01216** | **0.01857** | 200 | **0.00962** | **0.06069** | **0.02921** | 0.999 → 0.994 |

**与 Rec-R1 Table 3 对比（统一为百分数）：**

| 来源 / Split | Model / Experiment | R@10 | N@10 | R@50 | N@50 |
|---|---|---:|---:|---:|---:|
| Rec-R1 paper / Transductive test | GPT-4o + BM25 | 0.00 | 0.00 | 1.48 | 0.33 |
| Rec-R1 paper / Transductive test | Qwen-2.5-3B-Instruct + BM25 | 1.30 | 0.75 | 2.41 | 0.98 |
| Rec-R1 paper / Transductive test | **Rec-R1-3B + BM25** | **3.53** | **1.74** | **5.76** | **2.22** |
| Rec-R1 paper / Inductive test | GPT-4o + BM25 | 1.00 | 0.50 | 2.90 | 0.90 |
| Rec-R1 paper / Inductive test | Qwen-2.5-3B-Instruct + BM25 | 1.80 | 0.84 | 3.60 | 1.25 |
| Rec-R1 paper / Inductive test | **Rec-R1-3B + BM25** | **6.00** | **3.38** | **8.30** | **3.89** |
| Ours / mixed validation | Lucene metadata + original prompt, best step 150 | 1.98 | 0.87 | 5.63 | 1.64 |
| Ours / mixed validation | Lucene metadata + concise prompt, best step 200 | **2.30** | **1.05** | **6.07** | **1.86** |

论文结果来自 [Rec-R1 Table 3](https://arxiv.org/pdf/2503.24289)。论文数值原本就是百分数；我们的 decimal 指标在表中乘以 100。我们的 best concise checkpoint 在 R@50 上接近/略高于论文 transductive Rec-R1，但 NDCG@50 仍低于论文 Rec-R1；与 inductive Rec-R1 的差距更明显。

这不是严格同口径复现：论文报告由 best validation checkpoint 得到的 transductive / inductive test，我们当前报告的是未拆分的 mixed validation；backbone 分别为 Qwen-2.5-3B 和 Qwen3-4B，索引字段和训练 reward K 也不同。因此该表只能用于定位量级，不能据此声称超过 Rec-R1。

**问题：** 结果证明 policy 可以偶尔找到更好的 query，但没有形成稳定学习曲线。继续训练后，response 变长、KL 增大、query 质量退化；最后 checkpoint 明显不如中期 checkpoint。因此不能用“训练 reward 上升”概括结果，只能说存在可复现的局部最优。

**下一步：** 使用 validation NDCG early stopping 和 best-checkpoint selection；同时分析为什么标准 full-query NDCG 给不出足够稳定的组内 advantage。

## 2. 原始 retrieval reward 仍然稀疏

**一句话结论：** 即使移除 multi-intent，Amazon 的单 target + 43,982 item 全库检索仍然是稀疏奖励问题。

**做了什么：** 检查了训练/验证 reward、命中率、rank、query length、KL 和 rollout group 差异。将 reward depth 从 @50 扩到 @1000 后，更多样本获得了非零 NDCG，但前 50 命中仍然很少。

| Reward / evaluation 设置 | Target 数 | Item pool | Best Recall@50 | 未进入 Top-50 的样本 |
|---|---:|---:|---:|---:|
| Full-query NDCG@1000 reward；Recall@50 evaluation | 1 | 43,982 | 0.06069 | 约 93.9% |

**问题：** 每个样本只有一个 next-item target。一个 rollout 要先生成正确的 product type/entity，再由 BM25 在 43,982 个商品中把 target 排入前 K，才有 retrieval reward。大部分 rollout 同为 0 或非常接近，GRPO 组内缺少清晰排序信号；format reward 又很快饱和，无法帮助优化 query 内容。把 K 放大只能增加弱信号，不能告诉模型 query 中哪个 entity/component 产生了命中。

**下一步：** 保留 full-query NDCG 作为主 reward，同时增加 component-level 正向 credit，给 query 内部实体更细的归因信号。

## 3. Entity/component 级信用分配

**一句话结论：** Component reward 能识别哪些 entity 有帮助，但简单的正负 shaping 会引入新的 reward shortcut 和后期坍塌。

**做了什么：** 把 Boolean-style query 拆成最多 8 个 entity/product component，每个 component 单独跑 Lucene，记录 best/top/mean component NDCG、useful/noisy component rate。实际实现采用逐 component retrieval，没有使用 masked-query regression。Reward 形式为：

~~~text
R = full_query_NDCG + lambda_format * R_format
    + lambda_component * positive_component_NDCG
~~~

| 实验 | Step 0 NDCG@50 | Best NDCG@50 | Best step | Final NDCG@50 | Best Recall@50 | Final Recall@50 | Final parse |
|---|---:|---:|---:|---:|---:|---:|---:|
| Component v2：含 noise shaping | 0.01225 | 0.01598 | 125 | 0.00189 | 0.05332 | 0.00709 | 0.854 |
| Component v3：positive-only | **0.01234** | **0.01702** | 150 | **0.00919** | **0.05502** | **0.03006** | 0.500 |

**问题：** 惩罚零分 component 会鼓励模型删除 component、输出过短 query；只奖励正向 component 又可能鼓励堆叠实体。Component 数量本身会成为可利用的 shortcut，而且辅助 reward 的上升不保证 full-query retrieval 同步提升。

**下一步：** Component reward 只作为有上限的正向辅助项，并要求完整 query 合法后才生效；固定 component budget，加强 KL/长度控制，仍按 full-query validation NDCG 选择 checkpoint。

## 4. OPD teacher 可行性测试

**一句话结论：** 更大的 Qwen 没有提供更强的 retrieval query，当前只有 Sonnet 对 Qwen3-4B salvage 有小幅优势，适合 filtered OPD，不适合无过滤蒸馏。

**做了什么：** 在同一批 100 个 MIND impression 样本上，用完全相同的 history/profile 输入和 frozen BM25 evaluation，对比多个 zero-shot policy/teacher。Qwen3-4B 的主要问题是严格 JSON parse，因此评估时加入 bare-query salvage：只要模型生成了可用 query，即使 JSON 外壳错误，也提取 query 做 retrieval；salvage 后 parse success 为 0.96。

| Model | Parse success | NDCG@5 | Recall@5 |
|---|---:|---:|---:|
| Sonnet-strict | 0.99 | **0.2833** | **0.4342** |
| Qwen3-4B salvage | 0.96 | 0.2608 | 0.3717 |
| Qwen3-30B-A3B | 0.96 | 0.2461 | 0.3808 |
| Qwen3.5-4B | 0.89 | 0.2406 | 0.3517 |
| Qwen3.6-35B-A3B | 0.95 | 0.2295 | 0.3525 |

| 对比 | ΔNDCG@5 | ΔRecall@5 |
|---|---:|---:|
| Sonnet-strict − Qwen3-4B salvage | +0.0225 | +0.0625 |

Qwen3-30B-A3B 和 Qwen3.6-35B-A3B 都没有超过 4B salvage，说明模型更大不等于 retrieval query 更好。

**问题：** 这只是 teacher qualification，不是完整 OPD 训练结果。Sonnet 的平均提升也不大，而且并非每个样本都优于 student；如果无过滤蒸馏全部 Sonnet 输出，会把 teacher 的退化样本和风格差异一起写回 student。

**下一步：** 只在 student parse 失败或 retrieval reward 较低的样本上调用 Sonnet rewrite，并仅保留 teacher_reward > student_reward 的 improved pairs。先报告 improved-pair coverage 和平均 reward delta，再决定是否启动 filtered OPD。

## 5. 转向 MIND impression-level 单 query retrieval

**一句话结论：** MIND 当前 impression pool 能显著缩小搜索空间，是验证 retrieval-grounded GRPO 是否有效的更干净设置。

**做了什么：** 将任务定义为：

~~~text
history/profile -> one internal query
-> frozen BM25 over the hidden current impression pool
-> current-click NDCG@5
~~~

Policy 不看 candidate ID 或 candidate list；candidate pool 只在 frozen reward/evaluation 中使用。

| Split | 样本数 |
|---|---:|
| Train | 133,716 |
| Validation | 7,735 |
| Test | 15,514 |

模型 zero-shot 对比见 §4。该结果没有提供支持无过滤 Qwen-to-Qwen OPD 的证据。

**问题：** 更新 verl2 stack 后，Qwen3.5-4B 和 fallback Qwen3-4B-Instruct 都在 step 0 前因 vLLM EngineCore/KV-cache 初始化的 std::bad_alloc 退出，所以还没有 MIND impression GRPO 训练结果。

**下一步：** 恢复兼容的 verl/vLLM runtime 或修复 vLLM worker/KV-cache 分配，先完成 rollout n=4 smoke test。只有 base-to-GRPO NDCG@5 明确提升后，才恢复 multi-intent 或加入 filtered Sonnet OPD。

## 6. 当前结论

**一句话结论：** 当前重点不是继续堆 reward 项，而是先证明标准 full-query retrieval reward 能在受控搜索空间内稳定优化 policy。

**做了什么：** 对齐了 Rec-R1 的 sequential query-generation 任务，换成 Lucene BM25，验证了原始 NDCG reward、扩大 K 和 component-level credit，完成了 OPD teacher qualification，并准备了 MIND impression 单 query pipeline。

**问题：** Amazon 全库 next-item reward 过于稀疏；component shaping 虽然更密，但容易被 policy 利用；更大的 Qwen 不能提供可靠 teacher 增益；MIND 实验目前被 runtime 阻塞。

**下一步：** 第一优先级是跑通 MIND impression single-query、rollout n=4，比较 step 0 与 best checkpoint 的 NDCG@5/Recall@5。这个结果决定后续是否恢复 multi-intent、引入 filtered OPD，或继续做 component attribution。
