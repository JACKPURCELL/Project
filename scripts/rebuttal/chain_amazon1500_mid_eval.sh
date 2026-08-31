#!/usr/bin/env bash
# Dump the step-800 and step-1200 checkpoints of the 1,500-step Beauty run, greedy and
# temperature 0.8, so the 400 -> 800 -> 1200 -> 1500 curve can be read. The endpoint came out below
# the published 400-step run, so where the turn happens is the question these two answer.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
LOGD="$ROOT/logs/amazon_1500"; mkdir -p "$LOGD"
say(){ echo "[amz-mid $(date '+%m-%d %H:%M:%S')] $*"; }

while pgrep -f "[m]ain_ppo" >/dev/null || pgrep -f "[d]ump_artifacts" >/dev/null; do sleep 60; done

gpu=0
for S in 800 1200; do
  M="$ROOT/checkpoints/amazon_1500_merged_step$S"
  [ -d "$M" ] || { say "missing $M"; continue; }
  say "dumping step $S (greedy on GPU $gpu, t08 on GPU $((gpu+1)))"
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/dump_artifacts.py --task amazon \
    --arm intentq${S} --mode perintent --checkpoint "$M" \
    --out results/rebuttal/raw/amazon__intentq${S} --gpu-mem 0.35 \
    > "$LOGD/dump_${S}_greedy.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=$((gpu+1)) $PY scripts/rebuttal/dump_artifacts.py --task amazon \
    --arm intentq${S}_t08 --mode perintent --checkpoint "$M" \
    --out results/rebuttal/raw/amazon__intentq${S}_t08 --temperature 0.8 --seed 1 --gpu-mem 0.35 \
    > "$LOGD/dump_${S}_t08.log" 2>&1 &
  gpu=$(( gpu + 2 ))
done
wait
say "ALL DONE — raw/amazon__intentq{800,1200}{,_t08}"
