#!/usr/bin/env bash
# Dump the 1,500-step Beauty policy once training ends, in the artefact form the paper's Beauty
# tables are built from (dump_artifacts perintent), greedy and temperature 0.8. Both protocols —
# oracle-routed per intent and label-free fusion — are then computed offline from these dumps.
# Labels are new so amazon__intentq{,_t08} (the published dumps) are untouched.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
EXP=amazon_multi_intent_1500step
LOGD="$ROOT/logs/amazon_1500"; mkdir -p "$LOGD"
say(){ echo "[amz1500-eval $(date '+%m-%d %H:%M:%S')] $*"; }

say "waiting for training to finish"
while pgrep -f "[m]ain_ppo" >/dev/null; do sleep 120; done
STEP=$(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
say "training stopped at checkpoint $STEP"
[ "${STEP:-0}" -ge 1400 ] || { say "only $STEP of 1500 — not evaluating"; exit 1; }

MERGED="$ROOT/checkpoints/amazon_1500_merged_step$STEP"
if [ ! -d "$MERGED" ]; then
  say "merging $STEP"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$ROOT/checkpoints/$EXP/global_step_$STEP/actor" \
    --target_dir "$MERGED" >> "$LOGD/merge_final.log" 2>&1 || { say "MERGE FAILED"; exit 1; }
fi
say "merged: $(du -sh "$MERGED" | cut -f1)"

CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/dump_artifacts.py --task amazon --arm intentq1500 \
  --mode perintent --checkpoint "$MERGED" --out results/rebuttal/raw/amazon__intentq1500 \
  --gpu-mem 0.35 > "$LOGD/dump_greedy.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY scripts/rebuttal/dump_artifacts.py --task amazon --arm intentq1500_t08 \
  --mode perintent --checkpoint "$MERGED" --out results/rebuttal/raw/amazon__intentq1500_t08 \
  --temperature 0.8 --seed 1 --gpu-mem 0.35 > "$LOGD/dump_t08.log" 2>&1 &
wait
say "ALL DONE — raw/amazon__intentq1500{,_t08}"
