#!/usr/bin/env bash
# Second pass for the 2014-vintage Amazon replications (b14 Beauty, s14 Sports, t14 Toys), so their
# INTENT-Q rows carry the same best-of-2 the rest of the paper reports. Only our per-intent policies
# get a second sample; base and single-query arms stay greedy, as everywhere else.
# Sampling matches run_amazon_t08_now.sh: temperature 0.8, top-p 0.95, seed 1, row seed 0 untouched.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=$ROOT/checkpoints
B14=$CK/b14_multi_intent_merged_step350
BEAUTY=$CK/amazon_multi_intent_400step/global_step_400/actor/merged_hf
mkdir -p logs/bestof2_14
say(){ echo "[b2-14 $(date '+%m-%d %H:%M:%S')] $*"; }

# prefix | label | checkpoint
JOBS=(
  "b14|b14_b14trained_perintent_t08|$B14"
  "b14|b14_trained_perintent_t08|$BEAUTY"
  "s14|s14_b14transfer_perintent_t08|$B14"
  "s14|s14_trained_perintent_t08|$CK/s14_multi_intent_merged_step350"
  "t14|t14_b14transfer_perintent_t08|$B14"
  "t14|t14_trained_perintent_t08|$CK/t14_multi_intent_merged_step350"
)
gpu=0
for spec in "${JOBS[@]}"; do
  IFS='|' read -r pfx label ckpt <<< "$spec"
  say "launch $pfx/$label on GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix "$pfx" --arm perintent --checkpoint "$ckpt" --label "$label" \
    --n-per-intent 512 --seed 0 --temperature 0.8 --gen-seed 1 --gpu-mem 0.28 \
    > "logs/bestof2_14/${label}.log" 2>&1 &
  gpu=$(( gpu + 1 ))
done
wait
say "ALL DONE"
