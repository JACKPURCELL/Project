#!/usr/bin/env bash
# After the Video Games run finishes: merge, evaluate the VG-trained policy, and re-run the four
# transfer arms so every number has per-row values behind it.
#
# The transfer arms were already measured (base per-intent 0.0074 vs single 0.0035; Beauty-trained
# per-intent 0.0154 vs single 0.0080) but the first version of the eval script kept only the means,
# so none of those margins can carry a significance claim. Re-running is cheap next to the training
# that just happened, and it is the difference between a result and an anecdote.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK_ROOT="$ROOT/checkpoints/vg_multi_intent_400step"
BEAUTY="$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf"
say() { echo "[vg-post $(date +%H:%M:%S)] $*"; }

say "waiting for training..."
while true; do
  pgrep -f "run_amazon_multi_intent_grpo" >/dev/null && { sleep 120; continue; }
  STEP=$(cat "$CK_ROOT/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
  [ "${STEP:-0}" -ge "${MIN_STEP:-350}" ] && { say "finished at step $STEP"; break; }
  say "launcher gone at step ${STEP:-0}; waiting 10 min for a restart"
  sleep 600
  pgrep -f "run_amazon_multi_intent_grpo" >/dev/null && continue
  say "no restart; evaluating step ${STEP:-0}"; break
done

DIR="$CK_ROOT/global_step_$STEP/actor"
MERGED="$ROOT/checkpoints/vg_multi_intent_merged_step$STEP"
if [ ! -d "$MERGED" ]; then
  say "merging step $STEP"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$DIR" --target_dir "$MERGED" || { say "merge FAILED"; exit 1; }
fi

run() {  # label arm checkpoint
  say "$1"
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix vg --arm "$2" --checkpoint "$3" --label "$1" --n-per-intent 512 \
    || say "$1 FAILED"
}
# Re-run all four transfer arms (now with per-row output) plus the VG-trained policy.
run base_perintent          perintent "Qwen/Qwen3-4B-Instruct-2507"
run base_single             single    "Qwen/Qwen3-4B-Instruct-2507"
run beautytrained_perintent perintent "$BEAUTY"
run beautytrained_single    single    "$BEAUTY"
run vgtrained_perintent     perintent "$MERGED"
run vgtrained_single        single    "$MERGED"

say "report"
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_report.py --prefix vg
say "done"
