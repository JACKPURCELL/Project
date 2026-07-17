#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ubuntu/Project"
PYTHON="/home/ubuntu/miniconda3/envs/verl_old/bin/python"
OUT_DIR="${ROOT}/reports/mind_semantic_qwen_base_intent_retrieval_hourly_causal256_sampled"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON}" \
  "${ROOT}/scripts/eval_mind_semantic_qwen.py" \
  --eval-path "${ROOT}/data/processed/mind_semantic_intent_retrieval_causal_eval_256.parquet" \
  --out-dir "${OUT_DIR}" \
  --model-path Qwen/Qwen3-4B-Instruct-2507 \
  --backend transformers \
  --device cuda:0 \
  --batch-size 8 \
  --max-tokens 384 \
  --prompt-style intent_retrieval \
  --do-sample \
  --temperature 0.7 \
  --top-p 0.8 \
  --top-k 20 \
  --min-p 0.0 \
  --repetition-penalty 1.0 \
  --seed 20260713
