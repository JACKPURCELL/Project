#!/usr/bin/env bash
# The k-curve: how the decomposition margin moves as the visible history is cut back.
#
# No training and no re-indexing. The same trained checkpoint and the same catalogue index are used
# at every k; only the prompt's history block changes, and the rows, targets and gold intent labels
# are identical across k so the curve is paired.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
say(){ echo "[cold $(date '+%H:%M:%S')] $*"; }

JOBS=()
for p in vg cl sp st; do
  CK="$ROOT/checkpoints/${p}_multi_intent_merged_step400"
  for k in 1 2 3 5; do
    JOBS+=("${p}k${k}|$p|perintent|$CK")
    JOBS+=("${p}k${k}|$p|single|$CK")
  done
done
say "${#JOBS[@]} jobs"
i=0
for spec in "${JOBS[@]}"; do
  IFS='|' read -r pfx idx arm ck <<< "$spec"
  gpu=$(( i % 8 ))
  ( CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/category_transfer_eval.py \
      --prefix "$pfx" --index-prefix "$idx" --arm "$arm" --checkpoint "$ck" \
      --label "trained_${arm}" --n-per-intent 512 --gpu-mem 0.30 \
      > "logs/coldstart/${pfx}_${arm}.log" 2>&1 \
    && say "OK   ${pfx} ${arm}" || say "FAIL ${pfx} ${arm}" ) &
  i=$(( i + 1 ))
  if [ $(( i % 8 )) -eq 0 ]; then wait; say "wave $i/${#JOBS[@]}"; fi
done
wait
say "ALL DONE"
