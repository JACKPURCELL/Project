#!/usr/bin/env bash
# Evaluate the 5-intent policy once its training finishes, against the published 4-intent one.
#
# Both arms are scored on the same rows — the 5-rule test sample, 512 per stratum — so the pairing
# is exact. They differ only in lanes: the retrained policy generates five, the published one the
# four it was trained on (it never saw the category_shift system prompt, so giving it that lane
# would measure a zero-shot prompt rather than the baseline). Fusion is label-free; the per-intent
# oracle protocol is reported separately by `--extra`-free scoring downstream.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
EXP=amazon_intentq5_400step; CK=$ROOT/checkpoints
LOGD="$ROOT/logs/grpo_intentq5"; mkdir -p "$LOGD"
say(){ echo "[iq5-eval $(date '+%m-%d %H:%M:%S')] $*"; }
step_of(){ cat "$CK/$1/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0; }

say "waiting for training to reach 400"
while :; do
  s=$(step_of $EXP)
  [ "${s:-0}" -ge 380 ] && ! pgrep -f "[m]ain_ppo" >/dev/null && break
  sleep 180
done
STEP=$(step_of $EXP); say "training stopped at $STEP"
MERGED="$CK/${EXP}_merged_step$STEP"
if [ ! -d "$MERGED" ]; then
  say "merging"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$CK/$EXP/global_step_$STEP/actor" --target_dir "$MERGED" \
    >> "$LOGD/merge.log" 2>&1 || { say "MERGE FAILED"; exit 1; }
fi
while pgrep -f "[d]ump_artifacts.py" >/dev/null; do say "waiting for a dump to clear"; sleep 120; done

say "dumping intentq5 (5 lanes) and the published intentq (4 lanes) on the same rows"
CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/dump_artifacts.py --task amazon5 --arm intentq5 \
  --mode perintent --checkpoint "$MERGED" --out results/rebuttal/raw/amazon5__intentq5 \
  --gpu-mem 0.35 > "$LOGD/dump_intentq5.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY scripts/rebuttal/dump_artifacts.py --task amazon5_4lane --arm intentq4 \
  --mode perintent --checkpoint "$CK/amazon_multi_intent_400step/global_step_400/actor/merged_hf" \
  --out results/rebuttal/raw/amazon5_4lane__intentq4 --gpu-mem 0.35 \
  > "$LOGD/dump_intentq4.log" 2>&1 &
wait
say "scoring"
$PY scripts/rebuttal/intentq5_score.py > "$LOGD/score.log" 2>&1 || say "scoring failed"
say "ALL DONE -> $LOGD/score.log"
