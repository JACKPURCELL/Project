#!/usr/bin/env bash
# Persistent launcher for MIND impression-level history-only GRPO.
set -euo pipefail

cd /home/ubuntu/Project

EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_5_4b_mind_impression_history_ndcg5}
LOG_DIR=${LOG_DIR:-/home/ubuntu/Project/logs/grpo_mind_impression_history}
STDOUT_LOG=${STDOUT_LOG:-$LOG_DIR/stdout/${EXPERIMENT_NAME}.out}

mkdir -p "$(dirname "$STDOUT_LOG")"
exec > >(tee -a "$STDOUT_LOG") 2>&1

export EXPERIMENT_NAME
export LOG_DIR

echo "[$(date -Is)] starting $EXPERIMENT_NAME"
echo "stdout_log=$STDOUT_LOG"
echo "tensorboard_dir=$LOG_DIR/tensorboard/$EXPERIMENT_NAME"
echo "file_logger=$LOG_DIR/file/${EXPERIMENT_NAME}.jsonl"

exec /home/ubuntu/Project/src/run_mind_impression_grpo_verl.sh "$@"
