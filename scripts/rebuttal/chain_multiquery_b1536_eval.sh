#!/usr/bin/env bash
# Beauty MultiQuery-RL evaluated at step 300 — the last checkpoint before the response-cap collapse.
#
# Training drifted into max_response_length=1024 around step 330 (response_length/mean 1024.0,
# clip_ratio 1.0), so `</answer>` stopped being emitted and the parse rate fell 0.78 -> 0.20. That
# is the failure mode documented in app:e1. Step 400 therefore does not represent the arm; step 300
# is the last 50-multiple with the run still healthy (parse 0.81, mean score 0.289).
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
EXP=amazon_multiquery_1536_400step
LOGD="$ROOT/logs/mq_eval"; mkdir -p "$LOGD"
say(){ echo "[mq-b1536e $(date '+%m-%d %H:%M:%S')] $*"; }

while pgrep -f "[m]ain_ppo" >/dev/null; do say "waiting for a trainer to clear"; sleep 120; done
STEP=$(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
[ "${STEP:-0}" -ge 380 ] || { say "only reached step $STEP — not evaluating"; exit 1; }
MERGED="$ROOT/checkpoints/${EXP}_merged_step$STEP"
if [ ! -d "$MERGED" ]; then
  say "merging step $STEP"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$ROOT/checkpoints/$EXP/global_step_$STEP/actor" \
    --target_dir "$MERGED" >> "$LOGD/merge_amazon1536.log" 2>&1 || { say "MERGE FAILED"; exit 1; }
fi
say "dumping amazon at step $STEP (greedy + T=0.8)"
CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/dump_artifacts.py --task amazon --arm mqrl1536 \
  --mode multiquery --n-lanes 4 --checkpoint "$MERGED" \
  --out results/rebuttal/raw/amazon__mqrl1536 --gpu-mem 0.35 \
  > "$LOGD/dump_amazon1536_greedy.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY scripts/rebuttal/dump_artifacts.py --task amazon --arm mqrl1536_t08 \
  --mode multiquery --n-lanes 4 --checkpoint "$MERGED" \
  --out results/rebuttal/raw/amazon__mqrl1536_t08 --temperature 0.8 --seed 1 --gpu-mem 0.35 \
  > "$LOGD/dump_amazon1536_t08.log" 2>&1 &
wait
say "scoring"
$PY scripts/rebuttal/a1_fusion_eval.py --task amazon --extra mqrl1536,mqrl1536_t08 \
  > "$LOGD/fusion_amazon1536.log" 2>&1 || say "fusion eval failed"
say "DONE -> $LOGD/fusion_amazon1536.log"
