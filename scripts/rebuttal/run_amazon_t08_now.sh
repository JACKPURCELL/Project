#!/usr/bin/env bash
# The 2023 Beauty second pass, squeezed onto one GPU alongside the s14 training rather than queued
# behind it. 0.18 of 81.9GB is 14.7GB against ~27GB free at the trainer's observed peak.
set -u
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH=/home/ubuntu/Project/src:/home/ubuntu/Project/scripts/rebuttal
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=7
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
$PY scripts/rebuttal/dump_artifacts.py --task amazon --arm intentq_t08 --mode perintent \
  --checkpoint /home/ubuntu/Project/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf \
  --out results/rebuttal/raw/amazon__intentq_t08 --temperature 0.8 --seed 1 --gpu-mem 0.18 \
  --max-num-seqs 32
echo "dump rc=$?"
$PY scripts/rebuttal/bestof2_from_dumps.py --task amazon \
  --pass1 results/rebuttal/raw/amazon__intentq --pass2 results/rebuttal/raw/amazon__intentq_t08 \
  | tee results/rebuttal/bestof2_amazon.txt
echo "=== AMAZON BESTOF2 DONE ==="
