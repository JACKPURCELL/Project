#!/usr/bin/env bash
# The H1 comparison the report is still missing: TRAINED single-query vs TRAINED multi-intent (v7),
# same impressions, same union target, same pool. The old "0.371 < 0.412" compared an *untrained*
# single query against a *trained* multi-intent policy, so it confounded training with decomposition.
# Waits for the in-flight base rerun to release GPU 1 first.
set -uo pipefail
cd /home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/mind_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
say() { echo "[h1 $(date +%H:%M:%S)] $*"; }

# don't start while another vllm eval still holds the card
waited=0
while pgrep -f "eval_single_query_base" > /dev/null; do
  [ $((waited % 300)) -eq 0 ] && say "waiting for the base single-query eval to finish"
  sleep 60; waited=$((waited + 60))
  [ $waited -gt 5400 ] && { say "gave up waiting"; break; }
done

SINGLE=checkpoints/mind_single_query_multi_400step/global_step_400/actor/merged_hf
MULTI=checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf

for attempt in 1 2 3; do
  GM=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" \
       | awk -F', ' '{u=$2/$1; g=u+0.30; if (g>0.92) g=0.92; printf "%.2f", g}')
  say "A2 trained-vs-trained (attempt $attempt, gpu-mem $GM)"
  $PY scripts/eval_a2_single_vs_multi.py \
    --single-ckpt "$SINGLE" --multi-ckpt "$MULTI" \
    --test-glob 'data/processed/mind_single_query_multi_next1/test-*.parquet' \
    --max-impr ${MAX_IMPR:-600} --gpu-mem "$GM" --template-version v2 \
    --multi-label "v7-trained" \
    --out reports/mind_h1_trained_single_vs_v7.md > "logs/mind_h1_trained_try$attempt.log" 2>&1 \
    && { say "-> reports/mind_h1_trained_single_vs_v7.md"; break; }
  say "failed, retry in 180s"; sleep 180
done
say "DONE"
