#!/usr/bin/env bash
# Gemma 4 on Amazon Beauty 2023, scored exactly the way the published Qwen3-4B number was: the same
# artefact dump, the same intent-balanced rows, the same fixed score-norm fusion.
#
# It runs beside the MIND training on one card at a small memory fraction - chunked generation dropped
# that run's footprint from 77GB a card to about 30, so there is room.
set -uo pipefail
cd /home/ubuntu/Project
ENV=/home/ubuntu/miniconda3/envs/verl_fsdp_gemma
export PATH="$ENV/bin:$PATH"
export PYTHONPATH=/home/ubuntu/Project/src:/home/ubuntu/Project/scripts/rebuttal
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export AMAZON_EMBEDDING_URL=http://127.0.0.1:8001
export AMAZON_PRODUCT_EMBEDDING_CACHE=/home/ubuntu/Project/data/processed/amazon_qwen3_embedding_4b
CUDA_VISIBLE_DEVICES=7 "$ENV/bin/python" scripts/rebuttal/dump_artifacts.py \
  --task amazon --arm gemma4_intentq --mode perintent \
  --checkpoint /home/ubuntu/Project/checkpoints/gemma4_grpo_amazon_merged \
  --out results/rebuttal/raw/amazon__gemma4_intentq --gpu-mem 0.20 --max-num-seqs 16
echo "dump rc=$?"
"$ENV/bin/python" scripts/rebuttal/bestof2_from_dumps.py --task amazon \
  --pass1 results/rebuttal/raw/amazon__intentq \
  --pass2 results/rebuttal/raw/amazon__gemma4_intentq
echo "=== GEMMA AMAZON EVAL DONE ==="
