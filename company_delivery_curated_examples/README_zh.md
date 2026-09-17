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
- `results/evaluation_reports/`：checkpoint 的重要评测记录。
- `results/training_logs/`：两条主线的训练日志。

## Checkpoint

- `checkpoints/amazon_intentq_step400`
- `checkpoints/mind_intentq_step400`

两个目录均为 Hugging Face merged checkpoint，可由 Transformers 或 vLLM 直接加载。

## 代码入口

- `code/research_pipeline/training`：GRPO 训练脚本。
- `code/research_pipeline/data`：训练数据构建。
- `code/research_pipeline/prompts`：四类 intent prompt。
- `code/research_pipeline/reward`：检索奖励。
- `code/research_pipeline/retrieval`：Qwen3-Embedding-4B 客户端和索引。
- `code/research_pipeline/inference/dump_artifacts.py`：生成 query 并保存检索结果。
- `code/research_pipeline/inference/fusion.py`：融合算法；`advance` 为 round-robin。

完整推理依赖 Qwen3-Embedding-4B 的 OpenAI-compatible embedding endpoint。相同 retriever 生成的 Amazon 与 MIND catalog embedding 位于 `artifacts/catalog_indexes`。

运行 `python code/verify_delivery.py` 可检查目录完整性和结果结构；`MANIFEST.sha256.json` 保存全部交付文件的大小与 SHA-256。
