#!/usr/bin/env bash
# A third epoch on top of the two already trained: resume the same run and extend to 1,458 steps.
#
# verl's resume_mode defaults to auto, so pointing at the same CKPT dir picks up global_step_950 and
# recomputes current_epoch = 950 // 486 = 1, giving `for epoch in range(1, 3)` — epochs 2 and 3.
# Nothing else changes; step 400 and step 950 are already merged to HF elsewhere, so rotation
# (keep=4) cannot lose a reported point.
#
# No wait-for-GPU loop here on purpose: the previous version used `pgrep -f main_ppo`, which also
# matched the monitoring shells that mention that name, so the chain waited on itself forever.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PFX=b14; EXP=${PFX}_multi_intent_full_2ep
mkdir -p logs/grpo_${PFX}/stdout
say(){ echo "[b14-3ep $(date '+%m-%d %H:%M:%S')] $*"; }

say "resuming $EXP from step $(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt") to 1458"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
DATA_DIR=$ROOT/data/processed/${PFX}_multi_intent_full \
AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/${PFX}_qwen3_embedding_4b \
CKPT=$ROOT/checkpoints/$EXP \
EXPERIMENT_NAME=$EXP \
LOG_DIR=$ROOT/logs/grpo_${PFX} \
TOTAL_TRAINING_STEPS=1458 SAVE_FREQ=50 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_${PFX}_3ep \
bash scripts/run_amazon_multi_intent_grpo.sh trainer.total_epochs=3 trainer.resume_mode=auto \
  trainer.max_actor_ckpt_to_keep=4 \
  > logs/grpo_${PFX}/stdout/${EXP}_3ep.log 2>&1
rc=$?
say "exited rc=$rc at step $(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null)"
