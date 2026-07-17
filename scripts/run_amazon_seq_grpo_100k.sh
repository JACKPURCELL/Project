#!/usr/bin/env bash
# Launch the Amazon sequential 100k/5k GRPO run with persistent logs.
set -euo pipefail

cd /home/ubuntu/Project

EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_4b_amazon_seq_bm25_100k_ndcg50}
LOG_DIR=${LOG_DIR:-/home/ubuntu/Project/logs/grpo_amazon_seq}
STDOUT_LOG=${STDOUT_LOG:-$LOG_DIR/stdout/${EXPERIMENT_NAME}.out}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-781}

mkdir -p "$(dirname "$STDOUT_LOG")"
exec > >(tee -a "$STDOUT_LOG") 2>&1

export EXPERIMENT_NAME
export LOG_DIR

echo "[$(date -Is)] starting $EXPERIMENT_NAME"
echo "stdout_log=$STDOUT_LOG"
echo "tensorboard_dir=$LOG_DIR/tensorboard/$EXPERIMENT_NAME"
echo "file_logger=$LOG_DIR/file/${EXPERIMENT_NAME}.jsonl"

exec /home/ubuntu/Project/src/run_amazon_seq_grpo_verl.sh \
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
  "$@"
