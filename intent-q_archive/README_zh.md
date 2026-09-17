# INTENT-Q

[English](README.md) | [简体中文](README_zh.md)

面向推荐检索的多意图 query 生成与检索 pipeline。INTENT-Q 使用共享语言模型，为不同 intent 分别生成检索 query，通过 Qwen3-Embedding-4B 检索候选商品或新闻，并使用 round-robin 生成一个融合排名。

本项目提供 Amazon Beauty 和 MIND 两个任务的核心代码、GRPO 训练入口、merged checkpoint、预计算检索索引、示例请求和保存的推理结果。

## 快速开始

进入项目目录，计算检索指标：

```bash
cd intent-q_archive
python code/verify_delivery.py
```

该命令仅依赖 Python 标准库，读取排名 JSON 与对应目标标签，输出分 intent 和 fused 的 NDCG@10/100、Recall@10/100，并更新 `results/evaluation_metrics.json`。

## 方法概览

```text
用户历史与上下文
    → 四类 intent prompt
    → 共享语言模型生成四个 query
    → Qwen3-Embedding-4B 编码
    → 每个 intent 独立检索
    → round-robin 融合排名
```

| 任务 | Intent | 检索范围 |
| --- | --- | --- |
| Amazon Beauty | personalized、complementary、trending、brand_loyalty | 商品 catalog |
| MIND | personalized、exploratory、trending、zeitgeist | 当前 impression 的候选新闻 |

训练采用 GRPO，奖励由检索排名与输出格式构成。详细实现位于 `code/research_pipeline/reward/`。

## 项目结构

```text
intent-q_archive/
├── README.md                      # 英文文档
├── README_zh.md                   # 中文文档
├── code/
│   ├── verify_delivery.py          # 文件检查与检索指标评分
│   ├── environment.sh             # 项目路径与检索服务环境变量
│   ├── requirements_pipeline.txt  # 推理与数据处理依赖
│   └── research_pipeline/
│       ├── data/                  # 数据构建辅助代码
│       ├── prompts/               # Intent prompt
│       ├── retrieval/             # Embedding 客户端与索引加载
│       ├── reward/                # 检索奖励
│       ├── inference/             # Query 生成、检索与融合
│       └── training/              # GRPO 训练脚本
├── checkpoints/                   # Amazon、MIND merged checkpoint
├── artifacts/catalog_indexes/     # 商品与新闻的预计算 embedding
├── data/
│   ├── requests/                  # 新推理请求示例
│   ├── evaluation/                # 评测目标标签
│   └── processed/                 # 训练与验证 parquet
├── results/
│   ├── inference/                 # 保存的四个 intent 输出与 fused 输出
│   ├── evaluation_metrics.json    # 检索指标
│   ├── paper_tables_1_3.json       # 论文 Table 1/2/3 数值
│   ├── paper_table_4_mind.json     # 论文 Table 4 数值
│   ├── schema.json                # 推理输出字段说明
│   └── training_logs/             # 训练日志
└── config*.yaml                   # 数据处理配置
```

## 安装依赖

下文的环境配置与模型服务命令使用 Bash。

计算检索指标无需安装额外依赖。运行模型推理或数据处理时，在独立的 Python 环境中安装：

```bash
python -m pip install -r code/requirements_pipeline.txt
source code/environment.sh
```

模型服务需要与 GPU、CUDA 环境兼容的 PyTorch 和 vLLM。GRPO 训练还需要安装与训练脚本配置兼容的 `verl`；该依赖没有包含在上述 requirements 中。

## 检索指标评分

```bash
# 默认评分 @10 和 @100
python code/verify_delivery.py

# 只评分 @10
python code/verify_delivery.py --ks 10

# 同时生成文件 SHA-256 清单
python code/verify_delivery.py --write-manifest
```

评分输入为 `results/inference/{amazon,mind}.json` 和 `data/evaluation/{amazon,mind}_labels.json`。

- `intent_outputs`：评分对应 evaluation intent 的检索排名，使用该 intent 的相关目标。
- `fusion_output`：评分融合排名。Amazon 的目标是 held-out 购买商品；MIND 的目标是该 impression 候选池中全部已点击文章。
- `macro`：四个 intent 分组指标的等权平均。
- `sample_mean`：所有记录的平均。
- `natural_frequency_weighted`：按标签文件中的固定自然频率权重聚合分组指标。

NDCG 使用二值相关性和以 1 为起点的排名；Recall 是 cutoff 内命中的相关目标数除以该样本全部相关目标数。最多支持 @100，避免超过保存排名深度。标签缺失、样本 ID 不匹配或排名含重复 ID 时会报错。重复的 `source_row_id` 按不同 `example_id` 分别评分。

## 运行模型推理

推理入口是 `code/research_pipeline/inference/run_pipeline.py`。流程需要两个 OpenAI-compatible 服务：生成 query 的 `/v1/chat/completions` 和生成 embedding 的 `/v1/embeddings`。

### 1. 检查请求格式

```bash
python code/research_pipeline/inference/run_pipeline.py \
  --task amazon \
  --input data/requests/amazon_example.jsonl \
  --dry-run

python code/research_pipeline/inference/run_pipeline.py \
  --task mind \
  --input data/requests/mind_example.jsonl \
  --dry-run
```

`--dry-run` 仅验证输入与 prompt，不调用模型服务。请求采用 JSONL 格式，每行一个 JSON 对象，`row_id` 在同一个输入文件中必须唯一。

| 任务 | 请求字段 |
| --- | --- |
| Amazon | `row_id`、`purchase_history`、`recent_purchases`、`trending_context` |
| MIND | `row_id`、`long_term_history`、`current_session`、`trending_context`、`zeitgeist_context`、`candidate_news`、`candidate_ids` |

字段内容与格式可直接参照 `data/requests/` 中的两个示例。MIND 的 `candidate_ids` 必须是非空新闻 ID 列表，且都存在于新闻 embedding 索引中。

### 2. 启动 query 生成服务

以下命令在项目根目录执行。根据任务选择一个 checkpoint；两个示例使用相同端口，需要分别运行。

```bash
# Amazon Beauty
CUDA_VISIBLE_DEVICES=0 vllm serve checkpoints/amazon_intentq_step400 \
  --served-model-name intentq-amazon \
  --max-model-len 4608 \
  --host 127.0.0.1 --port 8000
```

```bash
# MIND
CUDA_VISIBLE_DEVICES=0 vllm serve checkpoints/mind_intentq_step400 \
  --served-model-name intentq-mind \
  --max-model-len 14848 \
  --host 127.0.0.1 --port 8000
```

Checkpoint 为 Hugging Face merged 模型，配置、tokenizer 和权重都位于各自目录。

### 3. 启动 embedding 服务

在另一个终端、同一 Python 环境中运行：

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-Embedding-4B \
  --runner pooling --task embed \
  --served-model-name Qwen/Qwen3-Embedding-4B \
  --dtype bfloat16 --max-model-len 512 \
  --host 127.0.0.1 --port 8001
```

需要提前准备 embedding 模型，或允许从 Hugging Face 下载。也可使用已有的兼容服务，确保其模型、输出维度和 query 编码方式与提供的 catalog 索引一致。示例分别使用 GPU 0 和 GPU 1，可按可用设备调整。

### 4. 生成 query、检索并融合

```bash
python code/research_pipeline/inference/run_pipeline.py \
  --task amazon \
  --input data/requests/amazon_example.jsonl \
  --generation-url http://127.0.0.1:8000 \
  --generation-model intentq-amazon \
  --embedding-url http://127.0.0.1:8001 \
  --output runs/amazon.json
```

MIND 在对应生成服务启动后执行：

```bash
python code/research_pipeline/inference/run_pipeline.py \
  --task mind \
  --input data/requests/mind_example.jsonl \
  --generation-url http://127.0.0.1:8000 \
  --generation-model intentq-mind \
  --embedding-url http://127.0.0.1:8001 \
  --output runs/mind.json
```

默认使用 `temperature=0`、`max_tokens=384`、`topk=100`，关闭 thinking。每条请求产生四个 intent 排名和一个 round-robin 融合排名。新结果写入 `runs/`。

## GRPO 训练

训练脚本默认使用单机 8 张 GPU、400 步训练以及 tensor parallel size 2。请先安装兼容的 `verl`，准备基础生成模型和 embedding 服务，再配置环境：

```bash
export VERL_ROOT=/path/to/verl
export MODEL_PATH=/path/to/Qwen3-4B-Instruct-2507
export PYTHON_BIN=python
source code/environment.sh
```

`MODEL_PATH` 指向训练所用的基础模型。本项目的 `*_step400` checkpoint 可直接用于推理。

训练数据默认路径为：

```text
data/processed/amazon_multi_intent_balanced_400/{train,val}-00000.parquet
data/processed/mind_candidate_aware_intent_next1_v7_balanced_400/{train,val}-00000.parquet
```

选择任务运行：

```bash
bash code/research_pipeline/training/run_amazon_multi_intent_grpo.sh
```

```bash
bash code/research_pipeline/training/run_mind_v7_subcat.sh
```

脚本通过 `DATA_DIR`、`MODEL_PATH` 和 `VERL_ROOT` 支持自定义路径，embedding 地址分别由 `AMAZON_EMBEDDING_URL` 和 `MIND_EMBEDDING_URL` 控制。训练期间的验证默认使用 `val` 数据。

## 数据与检索索引

模型推理直接使用 `artifacts/catalog_indexes/amazon/` 和 `artifacts/catalog_indexes/mind/` 中的 ID 与 embedding，无需重建索引。索引由 `meta.json`、ID `.npy` 和 embedding `.npy` 构成。

`code/research_pipeline/data/` 提供数据构建辅助代码，`config*.yaml` 指定数据位置。若要从原始数据重建训练样本或 catalog embedding，需要自行准备配置中引用的原始数据和中间 parquet；归档未包含完整的 Amazon、MIND 原始数据。

## 常见问题

**连接模型服务失败**：检查生成服务是否监听 8000、embedding 服务是否监听 8001。使用其他端口时，更新推理命令中的 URL 或训练环境变量。

**找不到模型或 tokenizer**：检查本地模型路径及 Hugging Face 缓存。训练脚本默认 `HF_HUB_OFFLINE=1`；需要联网下载时，先准备模型或显式设置 `HF_HUB_OFFLINE=0`。

**MIND 提示索引缺少 candidate ID**：确认输入请求的新闻 ID 来自当前 `artifacts/catalog_indexes/mind/` 索引。
