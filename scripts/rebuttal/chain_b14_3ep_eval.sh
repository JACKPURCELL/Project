#!/usr/bin/env bash
# Merge and evaluate the three-epoch checkpoint, in both scopes, greedy and temperature-0.8.
# Labels end in `full3ep` so the 400-step and 950-step points stay intact.
#
# The wait patterns are bracketed: an unbracketed `pgrep -f main_ppo` also matches the monitoring
# shells that mention that name, which deadlocked this chain earlier today.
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
say(){ echo "[b14-3ep-eval $(date '+%m-%d %H:%M:%S')] $*"; }

say "waiting for training to finish"
while pgrep -f "[m]ain_ppo" >/dev/null; do sleep 60; done
STEP=$(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
say "training stopped; latest checkpoint step $STEP"
if [ "${STEP:-0}" -lt 1400 ]; then say "only $STEP of 1458 — not evaluating"; exit 1; fi

MERGED="$ROOT/checkpoints/b14_full_merged_step$STEP"
if [ ! -d "$MERGED" ]; then
  say "merging step $STEP"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$ROOT/checkpoints/$EXP/global_step_$STEP/actor" \
    --target_dir "$MERGED" >> "$LOGD/merge_3ep.log" 2>&1 || { say "MERGE FAILED"; exit 1; }
fi
say "merged: $(du -sh "$MERGED" | cut -f1)"

ti(){ say "$1"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix $PFX --arm "$2" --checkpoint "$MERGED" --label "$1" --n-per-intent 512 --gpu-mem 0.30 \
  ${4:-} > "$LOGD/$1.log" 2>&1 || say "$1 FAILED"; }
fu(){ say "fusion $2 ($1)"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_fusion_eval.py \
  --prefix "$1" --index-prefix $PFX --checkpoint "$MERGED" --label "$2" --n-rows 2048 --seed 0 \
  --gpu-mem 0.30 --fusion "$FUSIONS" ${4:-} > "$LOGD/$1_$2.log" 2>&1 || say "$2 FAILED"; }

say "greedy pass"
ti b14_b14full3ep_perintent perintent 0 &
ti b14_b14full3ep_single    single    1 &
fu b14     b14full3ep_allfusion 2 &
fu b14_all b14full3ep_allfusion 3 &
wait

say "temperature-0.8 pass"
ti b14_b14full3ep_perintent_t08 perintent 0 "--temperature 0.8 --gen-seed 1" &
fu b14     b14full3ep_allfusion_t08 2 "--temperature 0.8 --gen-seed 1" &
fu b14_all b14full3ep_allfusion_t08 3 "--temperature 0.8 --gen-seed 1" &
wait
say "ALL DONE"
