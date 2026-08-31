#!/usr/bin/env bash
# The no-generation floor on the four replication catalogues, on the same rows as every other
# arm in Table 2. No model is loaded: the raw context blocks are the query.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
mkdir -p logs/concat4
gpu=0
for p in vg cl sp st; do
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix "$p" --arm concat --checkpoint Qwen/Qwen3-4B-Instruct-2507 \
    --label base_concat --n-per-intent 512 --seed 0 --gpu-mem 0.10 \
    > "logs/concat4/${p}.log" 2>&1 &
  gpu=$(( gpu + 1 ))
done
wait
echo "[concat4 $(date '+%H:%M:%S')] ALL DONE"
