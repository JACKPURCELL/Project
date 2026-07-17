#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/Project

EXPERIMENT_NAME=${EXPERIMENT_NAME:-mind_semantic_qwen3_4b_ndcg10}
LOG_DIR=${LOG_DIR:-/home/ubuntu/Project/logs/grpo_mind_semantic}
STDOUT_LOG=${STDOUT_LOG:-$LOG_DIR/stdout/$EXPERIMENT_NAME.out}

mkdir -p "$(dirname "$STDOUT_LOG")"
exec > >(tee -a "$STDOUT_LOG") 2>&1

export EXPERIMENT_NAME LOG_DIR
echo "[$(date -Is)] starting $EXPERIMENT_NAME"
echo "stdout_log=$STDOUT_LOG"
echo "tensorboard_dir=$LOG_DIR/tensorboard/$EXPERIMENT_NAME"
echo "file_logger=$LOG_DIR/file/$EXPERIMENT_NAME.jsonl"

exec /home/ubuntu/Project/src/run_mind_semantic_grpo_verl.sh "$@"
