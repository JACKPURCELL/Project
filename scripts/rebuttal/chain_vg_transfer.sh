#!/usr/bin/env bash
# Test C: does the Beauty-trained policy transfer to Video Games with no retraining?
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
BEAUTY=$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf
PFX=${PFX:-vg}
run() {  # label arm checkpoint
  echo "=== $1 ==="
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix "$PFX" --arm "$2" --checkpoint "$3" --label "$1" --n-per-intent 512 \
    || echo "$1 FAILED"
}
run base_perintent      perintent "Qwen/Qwen3-4B-Instruct-2507"
run base_single         single    "Qwen/Qwen3-4B-Instruct-2507"
run beautytrained_perintent perintent "$BEAUTY"
run beautytrained_single    single    "$BEAUTY"
echo "=== transfer chain done ==="
