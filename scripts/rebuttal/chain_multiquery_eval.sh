#!/usr/bin/env bash
# Evaluate both MultiQuery-RL (no intent labels) arms once BOTH trainings have finished.
#
# Evaluation is deliberately not interleaved with training: the two arms run back to back on all
# eight GPUs, and a dump sharing them has OOM-killed a trainer before. So this waits for both
# checkpoints to reach the full 400 steps AND for the trainer process to be gone.
#
# Dumps use --mode multiquery: the line contract the policy was trained on. Greedy and T=0.8 are
# both produced so the arm can be read against INTENT-Q greedy or against its best-of-2 row.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
LOGD="$ROOT/logs/mq_eval"; mkdir -p "$LOGD"
say(){ echo "[mq-eval $(date '+%m-%d %H:%M:%S')] $*"; }
step_of(){ cat "$ROOT/checkpoints/$1/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0; }

say "waiting for both MultiQuery-RL trainings to reach 400"
while :; do
  b=$(step_of amazon_multiquery_400step); m=$(step_of mind_multiquery_400step)
  if [ "${b:-0}" -ge 380 ] && [ "${m:-0}" -ge 380 ] && ! pgrep -f "[m]ain_ppo" >/dev/null; then break; fi
  sleep 180
done
say "beauty=$(step_of amazon_multiquery_400step) mind=$(step_of mind_multiquery_400step)"
curl -s -m 5 http://127.0.0.1:8001/v1/models >/dev/null || { say "embedding server is down"; exit 1; }

for pair in "amazon:amazon_multiquery_400step" "mind:mind_multiquery_400step"; do
  TASK="${pair%%:*}"; EXP="${pair##*:}"; STEP=$(step_of "$EXP")
  MERGED="$ROOT/checkpoints/${EXP}_merged_step$STEP"
  if [ ! -d "$MERGED" ]; then
    say "merging $EXP @ $STEP"
    CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
      --local_dir "$ROOT/checkpoints/$EXP/global_step_$STEP/actor" \
      --target_dir "$MERGED" >> "$LOGD/merge_$TASK.log" 2>&1 || { say "MERGE FAILED $TASK"; continue; }
  fi
  say "dumping $TASK (greedy + T=0.8), 4 taxonomy-free lanes"
  CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/dump_artifacts.py --task "$TASK" --arm mqrl \
    --mode multiquery --n-lanes 4 --checkpoint "$MERGED" \
    --out "results/rebuttal/raw/${TASK}__mqrl" --gpu-mem 0.35 \
    > "$LOGD/dump_${TASK}_greedy.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $PY scripts/rebuttal/dump_artifacts.py --task "$TASK" --arm mqrl_t08 \
    --mode multiquery --n-lanes 4 --checkpoint "$MERGED" \
    --out "results/rebuttal/raw/${TASK}__mqrl_t08" --temperature 0.8 --seed 1 --gpu-mem 0.35 \
    > "$LOGD/dump_${TASK}_t08.log" 2>&1 &
  wait
  say "scoring $TASK against the published arms"
  $PY scripts/rebuttal/a1_fusion_eval.py --task "$TASK" --extra mqrl,mqrl_t08 \
    > "$LOGD/fusion_${TASK}.log" 2>&1 || say "fusion eval failed for $TASK"
  say "$TASK done -> $LOGD/fusion_${TASK}.log"
done
say "ALL DONE"
