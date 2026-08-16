#!/usr/bin/env bash
# Post-training evaluation for the BLAIR / cross-domain run, on Rec-R1's own test set.
#
# Reports two columns deliberately:
#   without raw — the method's own number, and the only fair comparison against Rec-R1's
#                 rewrite-only system (23.04 vs 21.92 zero-shot)
#   with raw    — the deployable system. Reported for BOTH sides, because they could fuse the raw
#                 query too: zero-shot, raw+ours 23.90 vs raw+theirs 24.42 (p=0.13, a tie), so
#                 showing only raw+ours against their rewrite-only would be a rigged comparison.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
export BLAIR_MODEL=hyp1231/blair-roberta-large
IDX="$ROOT/data/processed/c4_blair_roberta_large"
QIDS="$ROOT/data/processed/c4_test_qids_crossdomain.json"
CKPT_ROOT="$ROOT/checkpoints/c4_xd_v4_blair_400step"
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
N=1722
say() { echo "[post $(date +%H:%M:%S)] $*"; }

say "waiting for training..."
while true; do
  pgrep -f "run_c4_blair_grpo" >/dev/null && { sleep 120; continue; }
  STEP=$(cat "$CKPT_ROOT/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
  if [ "${STEP:-0}" -ge "${MIN_STEP:-350}" ]; then say "finished at step $STEP"; break; fi
  say "launcher gone at step ${STEP:-0} (< ${MIN_STEP:-350}); waiting 10 min for a restart"
  sleep 600
  pgrep -f "run_c4_blair_grpo" >/dev/null && continue
  say "no restart; evaluating what exists at step ${STEP:-0}"
  break
done

DIR="$CKPT_ROOT/global_step_$STEP/actor"
MERGED="$ROOT/checkpoints/c4_xd_v4_blair_merged_step$STEP"
if [ ! -d "$MERGED" ]; then
  say "merging step $STEP"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$DIR" --target_dir "$MERGED" || { say "merge FAILED"; exit 1; }
fi

out="$ROOT/results/rebuttal/raw/c4blair__trained_v4.jsonl"
say "gen trained v4"
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_zeroshot.py --stage gen --model 4b --arm v4 \
  --n-rows $N --qids "$QIDS" --checkpoint "$MERGED" --gpu-mem 0.35 --out "$out" \
  || { say "gen FAILED"; exit 1; }
say "eval trained v4"
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_zeroshot.py --stage eval --model 4b --arm v4 \
  --retriever blair --index "$IDX" --out "$out" || { say "eval FAILED"; exit 1; }

say "report"
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_blair_posttrain_report.py
say "done"
