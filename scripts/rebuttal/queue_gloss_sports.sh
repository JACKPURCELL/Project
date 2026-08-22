#!/usr/bin/env bash
set -u
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH=/home/ubuntu/Project/src:/home/ubuntu/Project/scripts/rebuttal
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
echo "[gloss $(date +%H:%M:%S)] waiting for the s14 chain"
while pgrep -f "[m]ain_ppo" >/dev/null \
   || pgrep -f "[c]ategory_fusion_eval" >/dev/null \
   || pgrep -f "[c]ategory_transfer_eval" >/dev/null; do sleep 60; done
sleep 60
GA=data/gloss/ckpt/trained_models/sports-bestmodels/Llama-3.1-8B-ftsports_ep7_maxseq1024_bs4_acc4
CUDA_VISIBLE_DEVICES=0,1 $PY scripts/rebuttal/gloss_ckpt_on_2023.py --prefix sp --index-prefix sp \
  --adapter "$GA" --base unsloth/Meta-Llama-3.1-8B --n-rows 2048 --batch-size 8 --label 2023sp_8b
CUDA_VISIBLE_DEVICES=2 $PY scripts/rebuttal/gloss_ckpt_on_2023.py --prefix s14 --index-prefix s14 \
  --adapter "$GA" --base unsloth/Meta-Llama-3.1-8B --n-rows 2048 --batch-size 8 --label 2014sp_8b_sanity
echo "=== SPORTS TRANSFER DONE ==="
