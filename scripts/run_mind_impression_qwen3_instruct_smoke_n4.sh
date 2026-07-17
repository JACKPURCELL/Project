#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/Project

export MODEL_PATH=Qwen/Qwen3-4B-Instruct-2507
export EXPERIMENT_NAME=qwen3_4b_instruct_mind_impression_history_ndcg5_smoke_n4
export LOG_DIR=/home/ubuntu/Project/logs/grpo_mind_impression_history_qwen3_4b_instruct_smoke_n4
export CKPT=/home/ubuntu/Project/checkpoints/grpo_mind_impression_history_qwen3_4b_instruct_ndcg5_smoke_n4
export DATA_DIR=/home/ubuntu/Project/data/processed/mind_impression_grpo_history_smoke
export TOTAL_TRAINING_STEPS=50
export TRAIN_BATCH_SIZE=64
export PPO_MINI_BATCH_SIZE=16
export ROLLOUT_N=4
export ROLLOUT_TP=1
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.22
export ROLLOUT_MAX_NUM_BATCHED_TOKENS=2048
export ROLLOUT_MAX_NUM_SEQS=16
export MAX_MODEL_LEN=2048
export MAX_PROMPT_LENGTH=1536
export MAX_RESPONSE_LENGTH=128
export VAL_BEFORE_TRAIN=False
export LOG_VAL_GENERATIONS=4
export VLLM_USE_V1=0

exec /home/ubuntu/Project/scripts/run_mind_impression_grpo.sh
