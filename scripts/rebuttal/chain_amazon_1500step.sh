#!/usr/bin/env bash
# Beauty 2023 to 1,500 steps on the published balanced training set: is the 400-step run undertrained?
#
# Only the step count changes. Data is data/processed/amazon_multi_intent_balanced_400, byte-identical
# to the published run (12,800 rows, 3,200 per intent), so 1,500 steps is 3.75 epochs. Everything else
# — batch 32, rollout.n 4, 0.6*NDCG@500 + 0.4*AUC + format, rank_topk 500, lr 5e-7 — is untouched.
#
# Resumed from the published global_step_400 rather than retrained from zero: the LR is constant
# (lr_warmup_steps_ratio 0.0, warmup_style null, and b14 logged actor/lr 5e-07 at step 972), so
# resuming is equivalent to a clean 1,500-step run and saves 6.3 hours. resume_from_path reads the
# published checkpoint while default_local_dir writes elsewhere, so the published run is not touched.
#
# Wait patterns are bracketed: an unbracketed `pgrep -f main_ppo` also matches the monitoring shells
# that mention that name, which deadlocked an earlier chain.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
EXP=amazon_multi_intent_1500step
SRC="$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400"
mkdir -p logs/grpo_amazon_1500/stdout
say(){ echo "[amz1500 $(date '+%m-%d %H:%M:%S')] $*"; }

while pgrep -f "[m]ain_ppo" >/dev/null; do say "waiting for a trainer to clear"; sleep 120; done
[ -d "$SRC/actor" ] || { say "missing $SRC/actor"; exit 1; }

say "resuming from published step 400 -> 1500 (3.75 epochs over the balanced set)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
DATA_DIR=$ROOT/data/processed/amazon_multi_intent_balanced_400 \
AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/amazon_qwen3_embedding_4b \
CKPT=$ROOT/checkpoints/$EXP \
EXPERIMENT_NAME=$EXP \
LOG_DIR=$ROOT/logs/grpo_amazon_1500 \
TOTAL_TRAINING_STEPS=1500 SAVE_FREQ=50 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_amz1500 \
bash scripts/run_amazon_multi_intent_grpo.sh trainer.total_epochs=4 \
  trainer.resume_mode=resume_path trainer.resume_from_path="$SRC" \
  trainer.max_actor_ckpt_to_keep=4 \
  > logs/grpo_amazon_1500/stdout/${EXP}.log 2>&1
rc=$?
say "exited rc=$rc at step $(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null)"
