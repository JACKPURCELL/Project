#!/usr/bin/env bash
# Evaluate the full-training-set / two-epoch b14 policy, in both scopes, against the published
# one-epoch balanced run. Labels are new so nothing existing is overwritten:
#   transfer_b14__b14_b14full_{perintent,single}.json     oracle-routed per intent
#   fusion_b14{,_all}__b14full_allfusion.json             label-free, all six fusion rules
# `advance` leads FUSIONS because it is the rule the paper reports.
#
# Not chained to training on purpose: a run that dies early must not be evaluated as if it finished.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
PFX=b14; EXP=${PFX}_multi_intent_full_2ep
FUSIONS=advance,zmax,rrf60,rrf10,interleave,budget_split
LOGD="$ROOT/logs/b14_full"; mkdir -p "$LOGD"
say(){ echo "[b14-full-eval $(date '+%m-%d %H:%M:%S')] $*"; }

STEP=$(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
say "latest checkpoint step ${STEP:-0} of 974"
if [ "${STEP:-0}" -lt 900 ]; then
  say "only reached ${STEP:-0}; refusing to evaluate a half-trained policy (pass FORCE=1 to override)"
  [ "${FORCE:-0}" = "1" ] || exit 1
fi

MERGED="$ROOT/checkpoints/${PFX}_full_merged_step$STEP"
if [ ! -d "$MERGED" ]; then
  say "merging step $STEP"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$ROOT/checkpoints/$EXP/global_step_$STEP/actor" \
    --target_dir "$MERGED" >> "$LOGD/merge.log" 2>&1 || { say "MERGE FAILED"; exit 1; }
fi

ti(){ say "$1"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix $PFX --arm "$2" --checkpoint "$MERGED" --label "$1" --n-per-intent 512 --gpu-mem 0.30 \
  > "$LOGD/$1.log" 2>&1 || say "$1 FAILED"; }
fu(){ say "fusion $2 ($1)"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_fusion_eval.py \
  --prefix "$1" --index-prefix $PFX --checkpoint "$MERGED" --label "$2" --n-rows 2048 --seed 0 \
  --gpu-mem 0.30 --fusion "$FUSIONS" > "$LOGD/$1_$2.log" 2>&1 || say "$2 FAILED"; }

ti b14_b14full_perintent perintent 0 &
ti b14_b14full_single    single    1 &
fu b14     b14full_allfusion 2 &
fu b14_all b14full_allfusion 3 &
wait
say "greedy pass done"

# second sampling pass, matching the protocol the paper's INTENT-Q rows report
ti2(){ say "$1 t08"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix $PFX --arm "$2" --checkpoint "$MERGED" --label "${1}_t08" --n-per-intent 512 \
  --temperature 0.8 --gen-seed 1 --gpu-mem 0.30 > "$LOGD/${1}_t08.log" 2>&1 || say "$1 t08 FAILED"; }
fu2(){ say "fusion $2 t08 ($1)"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_fusion_eval.py \
  --prefix "$1" --index-prefix $PFX --checkpoint "$MERGED" --label "${2}_t08" --n-rows 2048 --seed 0 \
  --temperature 0.8 --gen-seed 1 --gpu-mem 0.30 --fusion "$FUSIONS" \
  > "$LOGD/$1_$2_t08.log" 2>&1 || say "$2 t08 FAILED"; }

ti2 b14_b14full_perintent perintent 0 &
fu2 b14     b14full_allfusion 2 &
fu2 b14_all b14full_allfusion 3 &
wait
say "ALL DONE"
