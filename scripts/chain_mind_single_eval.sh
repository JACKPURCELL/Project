#!/usr/bin/env bash
# Test-set eval of the TRAINED MIND single-query (multi-intent-aware) policy — the clean H1
# ablation number to replace the old non-comparable 0.371 in the report. Same candidate-pool
# protocol and same 2000-impression sample as the base single-query baseline.
set -uo pipefail
cd /home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/mind_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-7}

CK=checkpoints/mind_single_query_multi_400step/global_step_400/actor/merged_hf
$PY scripts/eval_single_query_base.py \
  --checkpoint "$CK" \
  --test-glob 'data/processed/mind_single_query_multi_next1/test-*.parquet' \
  --n 2000 --gpu-mem ${GPU_MEM:-0.24} --max-tokens ${MAX_TOKENS:-384} \
  --label "ours-single-query-trained-step400" \
  --out reports/testset_mind_single_query_trained.md
echo "[mind-single-eval] done -> reports/testset_mind_single_query_trained.md"
