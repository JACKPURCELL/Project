#!/usr/bin/env bash
set -euo pipefail

PY_ENV=${PY_ENV:-/home/ubuntu/miniconda3/envs/verl_old}
MODEL=${MODEL:-Qwen/Qwen3-Embedding-4B}
PORT=${PORT:-8001}
TP=${TP:-8}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.10}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-512}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-256}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export TOKENIZERS_PARALLELISM=false

exec "$PY_ENV/bin/vllm" serve "$MODEL" \
  --runner pooling \
  --task embed \
  --tensor-parallel-size "$TP" \
  --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --served-model-name "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT"

