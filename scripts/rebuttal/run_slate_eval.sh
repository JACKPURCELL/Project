#!/usr/bin/env bash
# Slate policy at step 250 (the reward peak) against step 400 (where the run ended), on the b14 rows
# the descriptive pipeline's published number uses.
set -uo pipefail
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH=/home/ubuntu/Project/src:/home/ubuntu/Project/scripts/rebuttal
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
export AMAZON_PRODUCT_EMBEDDING_CACHE=/home/ubuntu/Project/data/processed/b14title_qwen3_embedding_4b
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
for S in 250 400; do
  echo "[slate-eval $(date +%H:%M:%S)] step $S"
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/slate_model_eval.py \
    --prefix b14 --index-prefix b14title \
    --checkpoint /home/ubuntu/Project/checkpoints/b14_slate_400step/global_step_$S/actor/merged_hf \
    --label "slate_step$S" --gpu-mem 0.22
done
echo "=== SLATE EVAL DONE ==="
