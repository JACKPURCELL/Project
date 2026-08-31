#!/usr/bin/env bash
# Merge out the step-800 and step-1200 checkpoints before rotation removes them.
# keep=4 at SAVE_FREQ=50 means only 1350-1500 survive to the end, and b14 showed the intermediate
# points are what let "more steps" be separated from "converged"; 47GB of shards become ~8GB merged.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
EXP=amazon_multi_intent_1500step
mkdir -p logs/amazon_1500
say(){ echo "[amz-preserve $(date '+%m-%d %H:%M:%S')] $*"; }
latest(){ cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0; }

for TGT in 800 1200; do
  SAFE=$(( TGT + 50 ))     # one rotation short of deletion
  say "waiting for step $SAFE so $TGT is complete and still present"
  while [ "$(latest)" -lt "$SAFE" ]; do
    pgrep -f "[m]ain_ppo" >/dev/null || { say "trainer gone at $(latest); stopping"; exit 0; }
    sleep 120
  done
  SRC="$ROOT/checkpoints/$EXP/global_step_$TGT/actor"
  DST="$ROOT/checkpoints/amazon_1500_merged_step$TGT"
  if [ -d "$DST" ]; then say "$TGT already merged"; continue; fi
  [ -d "$SRC" ] || { say "global_step_$TGT already rotated away"; continue; }
  say "merging $TGT"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$SRC" --target_dir "$DST" >> logs/amazon_1500/merge_$TGT.log 2>&1
  say "merged $TGT rc=$? $(du -sh "$DST" 2>/dev/null | cut -f1)"
done
say "done"
