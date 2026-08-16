#!/usr/bin/env bash
# Post-training evaluation for C4, on the HELD-OUT split only.
#
# The zero-shot sweep sampled from all 21,223 queries, 15,000 of which are now training queries, so
# it cannot be reused as the base-model column of a base-vs-trained table. Everything here is
# regenerated on 2,048 queries drawn from the 5,223 held-out test qids, with the same seed for
# every arm so the paired bootstrap stays legal:
#
#   raw floor      the shopper's narrative, untouched              (no model)
#   base v1        Qwen3-4B-Instruct-2507, 3 lanes                 (untrained)
#   base single    Qwen3-4B-Instruct-2507, one blended query       (untrained)
#   trained v1     the GRPO policy, 3 lanes                        <- the result
#   trained single not run: no single-query training run exists yet, so the honest comparison for
#                  the H1 ablation is trained-v1 vs base-v1 vs raw.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
QIDS="$ROOT/data/processed/c4_multi_facet_v1/test_qids.json"
CKPT_ROOT="${CKPT_ROOT:-/tmp/c4_ckpt/c4_v1_400step}"
N=${N:-2048}
say() { echo "[posttrain $(date +%H:%M:%S)] $*"; }

# Training holds all 8 GPUs; wait it out rather than fighting for memory.
say "waiting for training to finish..."
while true; do
  if pgrep -f "run_c4_multi_facet_grpo" >/dev/null; then sleep 120; continue; fi
  # No launcher. Only proceed if the run actually reached the end; a crash (disk full, OOM) must
  # not be mistaken for completion and silently evaluated at whatever step it died on.
  STEP=$(cat "$CKPT_ROOT/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
  if [ "${STEP:-0}" -ge "${MIN_STEP:-350}" ]; then say "training finished at step $STEP"; break; fi
  say "launcher gone but only at step ${STEP:-0} (< ${MIN_STEP:-350}) — waiting 10 min in case it is being restarted"
  sleep 600
  if pgrep -f "run_c4_multi_facet_grpo" >/dev/null; then continue; fi
  say "still no launcher at step ${STEP:-0}; giving up and evaluating what exists"
  break
done

STEP=$(ls -d "$CKPT_ROOT"/global_step_* 2>/dev/null | sed 's/.*_//' | sort -n | tail -1)
if [ -z "${STEP:-}" ]; then say "FATAL: no checkpoint under $CKPT_ROOT"; exit 1; fi
DIR="$CKPT_ROOT/global_step_$STEP/actor"
say "latest checkpoint: step $STEP"

if [ ! -d "$DIR/merged_hf" ]; then
  say "merging"
  MERGED="$ROOT/checkpoints/c4_v1_merged_step$STEP"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$DIR" --target_dir "$MERGED" || { say "merge FAILED"; exit 1; }
  ln -sfn "$MERGED" "$DIR/merged_hf"
fi

gen_eval() {  # name, arm, checkpoint
  local name=$1 arm=$2 ck=$3
  local out="$ROOT/results/rebuttal/raw/c4test__${name}.jsonl"
  say "gen $name"
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_zeroshot.py --stage gen --model 4b \
    --arm "$arm" --n-rows "$N" --qids "$QIDS" --checkpoint "$ck" --gpu-mem 0.35 --out "$out" \
    || { say "$name gen FAILED"; return 1; }
  say "eval $name"
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_zeroshot.py --stage eval --model 4b \
    --arm "$arm" --out "$out" || say "$name eval FAILED"
}

gen_eval "raw"           raw    "Qwen/Qwen3-4B-Instruct-2507"
gen_eval "4b_v1"         v1     "Qwen/Qwen3-4B-Instruct-2507"
gen_eval "4b_single"     single "Qwen/Qwen3-4B-Instruct-2507"
gen_eval "trained_v1"    v1     "$DIR/merged_hf"

say "done — dumps under results/rebuttal/raw/c4test__*"

say "report"
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_posttrain_report.py \
  && say "-> results/rebuttal/C4_posttrain.md" || say "report FAILED"
