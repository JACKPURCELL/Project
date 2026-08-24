#!/usr/bin/env bash
# Second pass for the joint policy of app:joint, the last INTENT-Q variant without one.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=$ROOT/checkpoints/joint_multi_intent_merged_step350
mkdir -p logs/bestof2_joint
gpu=1
for p in sp cl; do
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix "$p" --arm perintent --checkpoint "$CK" --label "jointtrained_perintent_t08" \
    --n-per-intent 512 --seed 0 --temperature 0.8 --gen-seed 1 --gpu-mem 0.30 \
    > "logs/bestof2_joint/${p}_t08.log" 2>&1 &
  gpu=$(( gpu + 1 ))
done
wait
echo "JOINT DONE"
