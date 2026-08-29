#!/usr/bin/env bash
# Preserve a step-400 checkpoint from the full-set run before rotation removes it.
#
# The run keeps only the last 4 checkpoints at SAVE_FREQ=50, so global_step_400 is deleted once
# 450/500/550/600 exist. Step 400 is the matched-compute comparison against the published run
# (400 steps on the balanced 12,593-row sample); without it, "full set for two epochs" confounds
# more data with more optimisation. Merging to HF format also drops 47GB of FSDP shards to ~8GB.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
EXP=b14_multi_intent_full_2ep
SRC="$ROOT/checkpoints/$EXP/global_step_400/actor"
DST="$ROOT/checkpoints/b14_full_merged_step400"
mkdir -p logs/b14_full
say(){ echo "[preserve400 $(date '+%m-%d %H:%M:%S')] $*"; }

say "waiting for step 400 to be written and safely past"
while :; do
  cur=$(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
  # 450 means 400 is complete and still one rotation short of deletion (keep=4: 450,500,550,600)
  [ "${cur:-0}" -ge 450 ] && break
  # if training died before reaching 450, stop waiting
  pgrep -f main_ppo >/dev/null || { say "trainer gone at step ${cur:-0}; nothing to preserve"; exit 1; }
  sleep 120
done
[ -d "$SRC" ] || { say "global_step_400 already gone"; exit 1; }
say "merging step 400 -> $DST"
CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
  --local_dir "$SRC" --target_dir "$DST" > logs/b14_full/merge_step400.log 2>&1
say "merge rc=$? ; $(du -sh "$DST" 2>/dev/null | cut -f1)"
