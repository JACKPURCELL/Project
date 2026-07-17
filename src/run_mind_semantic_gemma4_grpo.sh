#!/usr/bin/env bash
set -euo pipefail

PROJ=${PROJ:-/home/ubuntu/Project}

export PY=${PY:-/home/ubuntu/miniconda3/envs/verl_fsdp_gemma/bin/python}
export MODEL_PATH=${MODEL_PATH:-$PROJ/models/gemma-4-E4B-it-text}
export DATA_DIR=${DATA_DIR:-$PROJ/data/processed/mind_semantic_grpo_v3}
export CKPT=${CKPT:-$PROJ/checkpoints/grpo_mind_semantic_gemma4_e4b_ndcg10_v1}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-mind_semantic_gemma4_e4b_ndcg10_v1}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
export ROLLOUT_N=${ROLLOUT_N:-4}
export ROLLOUT_TP=${ROLLOUT_TP:-4}
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.28}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.0}

exec "$PROJ/src/run_mind_semantic_grpo_verl.sh" \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.use_remove_padding=False \
  "$@"
