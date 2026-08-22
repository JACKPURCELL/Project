#!/usr/bin/env bash
# best-of-2 on the four replication datasets. One second pass per dataset at temperature 0.8 over the
# same rows, same checkpoint, same five-strategy grid as the greedy pass the tables came from.
#
# Four datasets run at once on four GPUs, clear of GPU 2 where the GLoSS 2014 sanity check still is.
set -u
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH=/home/ubuntu/Project/src:/home/ubuntu/Project/scripts/rebuttal
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python

i=0
for P in vg cl sp st; do
  GPU=$((3 + i)); i=$((i + 1))
  (
    CUDA_VISIBLE_DEVICES=$GPU $PY scripts/rebuttal/category_fusion_eval.py --prefix "$P" \
      --checkpoint "/home/ubuntu/Project/checkpoints/${P}_multi_intent_merged_step400" \
      --label "${P}trained_allfusion_t08" --n-rows 2048 --seed 0 --gen-seed 1 --temperature 0.8 \
      --fusion rrf60,rrf10,zmax,interleave,budget_split --gpu-mem 0.35
  ) > "logs/b14/bo2_${P}.log" 2>&1 &
done
wait
echo "[bo2 $(date +%H:%M:%S)] all second passes done"

for P in vg cl sp st; do
  $PY scripts/rebuttal/bestof2_from_rows.py --name "$P" \
    --pass1 "results/rebuttal/fusion_${P}__${P}trained_allfusion_rows.parquet" \
    --pass2 "results/rebuttal/fusion_${P}__${P}trained_allfusion_t08_rows.parquet" \
    --fusion zmax | tee "results/rebuttal/bestof2_${P}.txt"
done
echo "=== FOUR-DATASET BESTOF2 DONE ==="
