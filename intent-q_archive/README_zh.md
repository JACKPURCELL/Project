# INTENT-Q 公司交付包

本目录汇总 Beauty 与 MIND 两条主线的核心代码、merged checkpoint、检索索引、训练日志、论文 Table 1/2/3/4 和推理输出。

## 推理结果

- `results/inference/amazon.json`
- `results/inference/mind.json`
- `results/schema.json`


每条记录将四个 `intent_outputs` 与一个 `fusion_output` 放在一起，文件仅保留交付所需的输出字段。

## 论文结果

- `results/paper_tables_1_3.json`：当前论文 Table 1、Table 2、Table 3 的结构化结果。
- `results/paper_table_4_mind.json`：当前论文 Table 4 的 MIND 分 intent 结果。
- `results/evaluation_metrics.json`：保存推理结果的 NDCG、Recall 评分。
- `results/training_logs/`：两条主线的训练日志。

## Checkpoint

- `checkpoints/amazon_intentq_step400`
- `checkpoints/mind_intentq_step400`

两个目录均为 Hugging Face merged checkpoint，可由 Transformers 或 vLLM 直接加载。

## 代码入口

- `code/research_pipeline/training`：GRPO 训练脚本。
- `data/processed/`：已准备好的训练与验证数据。
- `code/research_pipeline/prompts`：四类 intent prompt。
- `code/research_pipeline/reward`：检索奖励。
- `code/research_pipeline/retrieval`：Qwen3-Embedding-4B 客户端和索引。
- `code/research_pipeline/inference/run_pipeline.py`：生成 query 并保存检索结果。
- `code/research_pipeline/inference/fusion.py`：round-robin 融合算法。

完整推理依赖 Qwen3-Embedding-4B 的 OpenAI-compatible embedding endpoint。相同 retriever 生成的 Amazon 与 MIND catalog embedding 位于 `artifacts/catalog_indexes`。

## 评分保存的推理结果

在交付目录运行：

```bash
python code/verify_delivery.py
```

脚本检查目录和结果结构，默认只读取 Amazon、MIND 各 2048 条保存结果及 `data/evaluation/` 中对应的目标标签，无需 GPU、模型服务或额外 Python 依赖，不读取完整测试集。终端打印 NDCG@10、Recall@10、NDCG@100、Recall@100，并写入 `results/evaluation_metrics.json`。这是保存排名的离线评分，不是重新运行 checkpoint 的单次推理评测。

- `intent_outputs`：每个 intent 评分其对应的 512 条示例，使用该 intent 的相关目标。
- `fusion_output`：直接评分 JSON 中已保存的融合排名，不重新融合。Amazon 使用目标购买商品；MIND 使用该 impression 候选池中全部已点击文章。
- `macro` 是四个分组指标的等权平均；`sample_mean` 是全部 2048 条的平均；`natural_frequency_weighted` 使用标签文件中固定的自然频率权重。分别保留这些聚合结果，避免混用。

可用 `python code/verify_delivery.py --ks 10` 只评分 @10。结果最多保存前 100 个 ID，脚本拒绝超过 100 的 cutoff。重复的 `source_row_id` 按不同 `example_id` 分别评分；缺失标签、ID 不匹配或排名出现重复 ID 会报错，不跳过样本。

`MANIFEST.sha256.json` 保存交付文件的大小与 SHA-256；运行 `python code/verify_delivery.py --write-manifest` 可在评分后更新清单。
