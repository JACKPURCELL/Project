#!/usr/bin/env bash
# b14 (Beauty 2014) on the FULL training set for two epochs, against the published run's one epoch
# over a balanced 12,593-row sample.
#
# Everything except the data directory is byte-identical to chain_b14_train.sh: batch 32, rollout.n 4,
# 0.6*NDCG@500 + 0.4*AUC + format, rank_topk 500, same embedding cache, same validation file (copied
# verbatim from the balanced run so validation is not a second variable).
#
# What changes: 15,573 rows instead of 12,593, at the catalogue's natural intent mix (trending 37.9%,
# complementary 22.3%, personalized 20.5%, brand-loyalty 19.2%) instead of 3,200 per intent. Two
# epochs at batch 32 is 974 steps. Evaluation is a MACRO over the four intents equally, so the
# unbalanced mix under-trains brand-loyalty relative to the published run; that is the thing this
# run measures.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PFX=b14
EXP=${PFX}_multi_intent_full_2ep
mkdir -p logs/grpo_${PFX}/stdout
say(){ echo "[b14-full $(date '+%m-%d %H:%M:%S')] $*"; }

say "waiting for any running trainer or eval to clear"
while pgrep -f "category_fusion_eval" >/dev/null || pgrep -f "category_transfer_eval" >/dev/null \
   || pgrep -f "main_ppo" >/dev/null; do sleep 60; done

say "training $EXP: 974 steps (2 epochs over 15,573 rows)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
DATA_DIR=$ROOT/data/processed/${PFX}_multi_intent_full \
AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/${PFX}_qwen3_embedding_4b \
CKPT=$ROOT/checkpoints/$EXP \
EXPERIMENT_NAME=$EXP \
LOG_DIR=$ROOT/logs/grpo_${PFX} \
TOTAL_TRAINING_STEPS=974 SAVE_FREQ=50 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_${PFX}_full \
bash scripts/run_amazon_multi_intent_grpo.sh trainer.total_epochs=2 trainer.max_actor_ckpt_to_keep=4 \
  > logs/grpo_${PFX}/stdout/${EXP}.log 2>&1
rc=$?
STEP=$(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
say "training exited rc=$rc at step $STEP"
