#!/usr/bin/env bash
# Second generation pass of the per-intent arm on the four replication datasets, so Table 2's
# last four columns can report the same best-of-2 quantity Beauty and MIND report.
#
# The published pass is greedy; this one is temperature 0.8 / top-p 0.95 / sampling seed 1, matching
# run_amazon_t08_now.sh so the four datasets are the same second sample as Beauty's. --seed stays 0,
# which is what picks the rows: both passes must see the identical (user, target, intent) keys or
# the per-row min is pairing different purchases.
#
# GPUs 0-3: 7 holds the gemma dump and every card holds the shared embedding server, so 0.30 of
# 81.9GB (24.6GB) leaves the server's 10.5GB untouched.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
mkdir -p logs/bestof2_perintent
say(){ echo "[b2 $(date '+%m-%d %H:%M:%S')] $*"; }

gpu=0
for p in vg cl sp st; do
  CK="$ROOT/checkpoints/${p}_multi_intent_merged_step400"
  log="logs/bestof2_perintent/${p}_t08.log"
  say "launch $p on GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix "$p" --arm perintent --checkpoint "$CK" \
    --label "${p}trained_perintent_t08" \
    --n-per-intent 512 --seed 0 --temperature 0.8 --gen-seed 1 --gpu-mem 0.30 \
    > "$log" 2>&1 &
  gpu=$(( gpu + 1 ))
done
wait
say "generation done"
$PY scripts/rebuttal/bestof2_transfer.py | tee results/rebuttal/bestof2_perintent_four.txt
say "ALL DONE"
