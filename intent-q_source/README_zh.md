# INTENT-Q

[English](README.md) | [简体中文](README_zh.md)

面向推荐检索的多意图 query 生成与检索 pipeline。一个共享语言模型为不同 intent 分别生成 query，经 Qwen3-Embedding-4B 编码后独立检索，再用 round-robin 得到一个融合排名。

本项目提供 Amazon Beauty 和 MIND 两个任务的数据处理、prompt、检索、奖励、推理与 GRPO 训练代码。运行模型推理需要自行准备模型和 catalog embedding；训练还需要原始数据或已处理的 parquet。

## 方法概览

```text
用户历史与上下文
    → 四类 intent prompt
    → 共享语言模型生成四个 query
    → Embedding 编码与独立检索
    → round-robin 融合排名
```

| 任务 | Intent | 检索范围 |
| --- | --- | --- |
| Amazon Beauty | personalized、complementary、trending、brand_loyalty | 商品 catalog |
| MIND | personalized、exploratory、trending、zeitgeist | 当前 impression 候选新闻 |

## 安装

下文的环境配置与模型服务命令使用 Bash，在项目根目录执行。

```bash
cd intent-q_source
python -m pip install -r requirements.txt
source code/environment.sh
```

生成与 embedding 服务需要兼容 GPU、CUDA 环境的 PyTorch 和 vLLM。GRPO 训练还需安装与训练脚本配置兼容的 `verl`，该依赖没有包含在 requirements 中。

## 快速开始：检查输入

以下是演示字段格式的合成请求，可直接创建两个 JSONL 文件：

```bash
mkdir -p inputs
cat > inputs/amazon.jsonl <<'JSONL'
{"row_id":"amazon-demo","purchase_history":"- Skin Care | Example Brand | Daily moisturizer","recent_purchases":"- Skin Care | Example Brand | Daily moisturizer","trending_context":"Popular categories: sunscreen, facial cleansers"}
JSONL
cat > inputs/mind.jsonl <<'JSONL'
{"row_id":"mind-demo","long_term_history":"- [technology] New advances in renewable energy","current_session":"- [sports] Local team wins a match","trending_context":"Popular topic: renewable energy","zeitgeist_context":"Recent topic: electric vehicles","candidate_news":"1. [technology] New electric vehicle announced\n2. [sports] Match preview","candidate_ids":["N001","N002"]}
JSONL
```

验证请求与 prompt，无需启动模型服务：

```bash
python code/research_pipeline/inference/run_pipeline.py \
  --task amazon --input inputs/amazon.jsonl --dry-run

python code/research_pipeline/inference/run_pipeline.py \
  --task mind --input inputs/mind.jsonl --dry-run
```

每个任务应输出 `validated 1 requests, 4 intent prompts`。MIND 示例中的新闻 ID 仅用于格式演示；实际检索时，应替换为索引中的有效 ID，并填写对应新闻内容。

## 模型推理

### 1. 准备模型和检索索引

准备支持当前 prompt 格式的生成模型，例如 Qwen3-4B-Instruct-2507 或经过训练的模型。索引文件布局如下，embedding 的每一行必须与 ID 数组的相同行对应：

```text
artifacts/catalog_indexes/
├── amazon/
│   ├── item_ids.npy
│   ├── item_embeddings.npy
│   └── meta.json
└── mind/
    ├── news_ids.npy
    ├── news_embeddings.npy
    └── meta.json
```

ID 数组应为可通过 `allow_pickle=False` 加载的字符串数组，embedding 应为二维、归一化的浮点数组。Query 与 catalog 必须使用一致的 embedding 模型和输出维度。索引也可放在其他位置，通过 `--catalog-dir` 指定。

索引构建入口为：

- `code/research_pipeline/retrieval/precompute_amazon_product_embeddings.py`：通过 `--pool` 和 `--docs` 读取商品 parquet，使用 `--out` 指定输出目录。
- `code/research_pipeline/retrieval/precompute_mind_qwen_embeddings.py`：读取 `config_sft.yaml` 中指定的新闻元数据和实体词表，使用 `--out_dir` 指定输出目录。

两个入口都需要准备对应的输入数据和 embedding 服务，可运行 `--help` 查看参数。

### 2. 启动 query 生成服务

在项目根目录运行，模型路径替换为自己的本地模型：

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve /path/to/your-model \
  --served-model-name intentq-amazon \
  --max-model-len 4608 \
  --host 127.0.0.1 --port 8000
```

MIND 使用较长上下文，启动对应服务时将 served model name 改为 `intentq-mind`，将 `--max-model-len` 改为 `14848`。两个任务可分别运行，也可接入自己已有的 OpenAI-compatible 生成服务。

### 3. 启动 embedding 服务

在另一个终端、同一 Python 环境中运行：

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-Embedding-4B \
  --runner pooling --task embed \
  --served-model-name Qwen/Qwen3-Embedding-4B \
  --dtype bfloat16 --max-model-len 512 \
  --host 127.0.0.1 --port 8001
```

需要提前准备 embedding 模型或允许下载。示例分别使用 GPU 0 和 GPU 1，可按可用设备调整。

### 4. 生成 query、检索并融合

```bash
python code/research_pipeline/inference/run_pipeline.py \
  --task amazon \
  --input inputs/amazon.jsonl \
  --generation-url http://127.0.0.1:8000 \
  --generation-model intentq-amazon \
  --embedding-url http://127.0.0.1:8001 \
  --catalog-dir /path/to/amazon-index \
  --output runs/amazon.json
```

MIND 使用对应请求、生成模型和新闻索引：

```bash
python code/research_pipeline/inference/run_pipeline.py \
  --task mind \
  --input inputs/mind.jsonl \
  --generation-url http://127.0.0.1:8000 \
  --generation-model intentq-mind \
  --embedding-url http://127.0.0.1:8001 \
  --catalog-dir /path/to/mind-index \
  --output runs/mind.json
```

默认参数为 `temperature=0`、`max_tokens=384`、`topk=100`，关闭 thinking。输出 JSON 的 `records` 中，每条记录包括：

| 字段 | 含义 |
| --- | --- |
| `example_id` | 当前输出文件中的示例 ID |
| `source_row_id` | 输入的 `row_id` |
| `intent_outputs` | 四个 intent 的 query、解析状态与检索 ID 排名 |
| `fusion_output` | Round-robin 策略及融合 ID 排名 |

评分需要自行提供与请求对应的相关目标。

## GRPO 训练

数据构建辅助代码位于 `code/research_pipeline/data/`，数据路径由根目录的 `config*.yaml` 指定。请先准备配置引用的原始数据和中间 parquet；各数据脚本的输入与输出以其参数和代码为准。

训练脚本默认使用单机 8 张 GPU、400 步训练和 tensor parallel size 2。安装兼容的 `verl`，准备基础模型、embedding 服务及训练数据后，设置环境：

```bash
export VERL_ROOT=/path/to/verl
export MODEL_PATH=/path/to/Qwen3-4B-Instruct-2507
export PYTHON_BIN=python
source code/environment.sh
```

训练 parquet 应包含脚本配置使用的 `prompt`、`reward_model` 和 `extra_info`。默认目录为：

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

可以通过 `DATA_DIR`、`MODEL_PATH` 和 `VERL_ROOT` 配置自己的路径。Embedding 服务地址由 `AMAZON_EMBEDDING_URL`、`MIND_EMBEDDING_URL` 控制，索引路径由 `AMAZON_PRODUCT_EMBEDDING_CACHE`、`MIND_NEWS_EMBEDDING_CACHE` 控制。训练验证使用自己的 `val` parquet。

训练脚本默认 `HF_HUB_OFFLINE=1`，请先准备模型缓存；需要下载时可显式设置 `HF_HUB_OFFLINE=0`。

## 项目结构

```text
intent-q_source/
├── README.md
├── README_zh.md
├── requirements.txt
├── .gitignore
├── config*.yaml
└── code/
    ├── environment.sh
    ├── requirements_pipeline.txt
    └── research_pipeline/
        ├── data/        # 数据构建与上下文处理
        ├── prompts/     # Intent prompt
        ├── retrieval/   # Embedding 客户端与索引构建
        ├── reward/      # 检索排名与格式奖励
        ├── inference/   # Query 生成、检索、融合
        └── training/    # GRPO 训练入口
```

`.gitignore` 将本地数据、模型、索引及运行输出排除在版本控制之外。
