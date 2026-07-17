#!/usr/bin/env bash
# Persistent launcher for the Rec-R1-style Amazon Beauty sequential run.
set -euo pipefail

cd /home/ubuntu/Project

EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_4b_amazon_paper_seq_lucene_ndcg1000}
LOG_DIR=${LOG_DIR:-/home/ubuntu/Project/logs/grpo_amazon_paper_seq_lucene}
STDOUT_LOG=${STDOUT_LOG:-$LOG_DIR/stdout/${EXPERIMENT_NAME}.out}

mkdir -p "$(dirname "$STDOUT_LOG")"
exec > >(tee -a "$STDOUT_LOG") 2>&1

export EXPERIMENT_NAME
export LOG_DIR

echo "[$(date -Is)] starting $EXPERIMENT_NAME"
echo "stdout_log=$STDOUT_LOG"
echo "tensorboard_dir=$LOG_DIR/tensorboard/$EXPERIMENT_NAME"
echo "file_logger=$LOG_DIR/file/${EXPERIMENT_NAME}.jsonl"

exec /home/ubuntu/Project/src/run_amazon_paper_seq_grpo_verl.sh "$@"
