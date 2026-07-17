#!/usr/bin/env bash
set -euo pipefail

SESSION=${SESSION:-amazon_semantic_run}
JSONL=${JSONL:-/home/ubuntu/Project/logs/grpo_amazon_semantic/file/amazon_semantic_qwen3_4b_ndcg2000_v1.jsonl}
FIGURE=${FIGURE:-/home/ubuntu/Project/reports/figures/amazon_semantic_qwen3_4b_ndcg2000_v1.png}
STATUS=${STATUS:-/home/ubuntu/Project/logs/grpo_amazon_semantic/amazon_semantic_qwen3_4b_ndcg2000_v1.status}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib-amazon-semantic}

while tmux has-session -t "$SESSION" 2>/dev/null; do
  sleep 60
done

if [[ -s "$JSONL" ]]; then
  /home/ubuntu/miniconda3/envs/plot/bin/python \
    /home/ubuntu/Project/src/plot_amazon_semantic_grpo.py "$JSONL" "$FIGURE"
  tail -n 1 "$JSONL" > "$STATUS"
else
  printf 'training ended without a JSONL log\n' > "$STATUS"
  exit 1
fi
