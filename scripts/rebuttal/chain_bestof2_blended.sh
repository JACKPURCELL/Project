#!/usr/bin/env bash
# Second pass for the *blended* single-query arm on every task, so a best-of-2 \sys can be compared
# against a best-of-2 baseline instead of a one-sample one. Same sampling as everywhere else:
# temperature 0.8, top-p 0.95, seed 1; the greedy pass is untouched.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=$ROOT/checkpoints
mkdir -p logs/bestof2_blended
say(){ echo "[b2sq $(date '+%m-%d %H:%M:%S')] $*"; }

CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/dump_artifacts.py --task amazon --arm single_trained_t08 \
  --mode singlemulti --checkpoint "$CK/amazon_single_query_multi_400step/global_step_240/actor/merged_hf" \
  --out results/rebuttal/raw/amazon__single_trained_t08 --temperature 0.8 --seed 1 --gpu-mem 0.30 \
  > logs/bestof2_blended/amazon_sq.log 2>&1 &

CUDA_VISIBLE_DEVICES=1,2,3,4 $PY scripts/rebuttal/dump_artifacts.py --task mind --arm single_trained_t08 \
  --mode singlemulti --checkpoint "$CK/mind_single_query_multi_400step/global_step_400/actor/merged_hf" \
  --out results/rebuttal/raw/mind__single_trained_t08 --temperature 0.8 --seed 1 --tp 4 --gpu-mem 0.40 \
  > logs/bestof2_blended/mind_sq.log 2>&1 &

gpu=5
for p in vg cl sp; do
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix "$p" --arm single --checkpoint "$CK/${p}_multi_intent_merged_step400" \
    --label "${p}trained_single_t08" \
    --n-per-intent 512 --seed 0 --temperature 0.8 --gen-seed 1 --gpu-mem 0.28 \
    > "logs/bestof2_blended/${p}_sq.log" 2>&1 &
  gpu=$(( gpu + 1 ))
done
wait
say "wave 1 done; steam"
CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix st --arm single --checkpoint "$CK/st_multi_intent_merged_step400" \
  --label "sttrained_single_t08" \
  --n-per-intent 512 --seed 0 --temperature 0.8 --gen-seed 1 --gpu-mem 0.30 \
  > logs/bestof2_blended/st_sq.log 2>&1
say "ALL DONE"
