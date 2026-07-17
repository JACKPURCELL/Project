#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ubuntu/Project"

export DATA_DIR="${ROOT}/data/processed/mind_semantic_intent_causal_balanced_400"
export VAL_FILE="${ROOT}/data/processed/mind_semantic_intent_retrieval_causal_eval_256.parquet"
export EXPERIMENT="${EXPERIMENT:-mind_semantic_qwen3_4b_intent_causal_reward_v2_400step}"
export TOTAL_STEPS="${TOTAL_STEPS:-400}"
export TRAIN_BATCH_SIZE=64
export VAL_MAX_SAMPLES=256
export SAVE_FREQ=25
export TEST_FREQ=10
export VAL_BEFORE_TRAIN=True

export DATA_SHUFFLE=False
export NORM_ADV_BY_STD=False
export LAMBDA_RANK_PERCENTILE=0.1
export LAMBDA_SEMANTIC=0.0
export LAMBDA_FORMAT=0.0

export VAL_DO_SAMPLE=True
export VAL_TEMPERATURE=0.7
export VAL_TOP_P=0.8
export VAL_TOP_K=20

exec bash "${ROOT}/scripts/run_mind_semantic_grpo_b2.sh"
