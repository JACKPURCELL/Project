#!/usr/bin/env bash
# Launch an Amazon Beauty BM25 direct-GRPO pilot with persistent local logs.
set -euo pipefail

cd /home/ubuntu/Project

EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_4b_amazon_no_warmup_grpo_bm25_pilot}
LOG_DIR=${LOG_DIR:-/home/ubuntu/Project/logs/grpo_amazon_direct}
STDOUT_LOG=${STDOUT_LOG:-$LOG_DIR/stdout/${EXPERIMENT_NAME}.out}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-100}

mkdir -p "$(dirname "$STDOUT_LOG")"
exec > >(tee -a "$STDOUT_LOG") 2>&1

export EXPERIMENT_NAME
export LOG_DIR

echo "[$(date -Is)] starting $EXPERIMENT_NAME"
echo "stdout_log=$STDOUT_LOG"
echo "tensorboard_dir=$LOG_DIR/tensorboard/$EXPERIMENT_NAME"
echo "file_logger=$LOG_DIR/file/${EXPERIMENT_NAME}.jsonl"

exec /home/ubuntu/Project/src/run_amazon_grpo_verl.sh \
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
  trainer.total_epochs=1 \
  "$@"
