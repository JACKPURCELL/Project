#!/usr/bin/env bash
# After joint training (Beauty + Video Games + Clothing, Sports held out entirely):
#   1. evaluate the joint policy on the HELD-OUT category, Sports
#   2. rebuild the G2 table with all three alternative encoders in one file
#
# The Sports evaluation is the point of the joint run. Sports already has both reference numbers:
# a Beauty-only policy transfers to it at +0.0147 (p<0.0001) and a Sports-specific policy adds
# +0.0104 decomposition. If a policy trained on three categories — never on Sports — matches or
# beats the Sports-specific one, "retrain per domain" stops being a requirement.
#
# The training budget was held at 12,800 rows and 400 steps, identical to every single-category
# run, so joint-vs-single compares the data *mix*, not the data *volume*.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
PY2=/home/ubuntu/miniconda3/envs/verl2/bin/python
CK_ROOT="$ROOT/checkpoints/joint_multi_intent_400step"
say(){ echo "[joint-post $(date +%H:%M:%S)] $*"; }

say "waiting for joint training..."
while true; do
  pgrep -f "run_joint_multi_intent_grpo" >/dev/null && { sleep 120; continue; }
  STEP=$(cat "$CK_ROOT/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
  [ "${STEP:-0}" -ge "${MIN_STEP:-350}" ] && { say "finished at step $STEP"; break; }
  say "launcher gone at step ${STEP:-0}; waiting 10 min for a restart"
  sleep 600
  pgrep -f "run_joint_multi_intent_grpo" >/dev/null && continue
  say "no restart; evaluating step ${STEP:-0}"; break
done

MERGED="$ROOT/checkpoints/joint_multi_intent_merged_step$STEP"
if [ ! -d "$MERGED" ]; then
  say "merging step $STEP"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$CK_ROOT/global_step_$STEP/actor" --target_dir "$MERGED" \
    || { say "merge FAILED"; exit 1; }
fi

# ---- the held-out category ---------------------------------------------------
for arm in perintent single; do
  say "Sports (held out): joint policy, $arm"
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix sp --arm "$arm" --checkpoint "$MERGED" --label "jointtrained_$arm" \
    --n-per-intent 512 || say "$arm FAILED"
done
# ---- and one category it did train on, as the in-distribution reference ------
for arm in perintent single; do
  say "Clothing (in training mix): joint policy, $arm"
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix cl --arm "$arm" --checkpoint "$MERGED" --label "jointtrained_$arm" \
    --n-per-intent 512 || say "$arm FAILED"
done
for p in sp cl; do
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_report.py --prefix $p || true
done

# ---- one complete G2 table ---------------------------------------------------
say "G2: all three alternative encoders in one table"
CUDA_VISIBLE_DEVICES=7 $PY2 scripts/rebuttal/g2_cross_retriever.py \
  --encoders bge-base-en-v1.5,e5-large-v2,blair-roberta-large || say "G2 FAILED"
say "ALL DONE"
