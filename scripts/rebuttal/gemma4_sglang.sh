#!/usr/bin/env bash
# Gemma 4 on Amazon, with SGLang as the rollout backend instead of vLLM.
#
# verl's FSDP-to-vLLM weight sync is what breaks Gemma 4: the same checkpoint served by a standalone
# vLLM answers 8/8 on real training prompts, while inside verl every rollout is random tokens and
# parse_success sits at 0.000 - under both flash attention and sdpa, and both before and after the text
# tower was extracted from the multimodal wrapper. verl calls vLLM's own `model.load_weights()`, so
# whatever it cannot map it skips without raising, and the unmapped parameters stay at their random
# initialisation. SGLang is the other registered rollout backend and syncs weights through its own
# path, so it is the cheap thing to try before rewriting the pipeline onto TRL.
#
# The actor keeps the conservative settings: Gemma 4's head dimension trips flash-attn's 256 limit in
# the log-prob pass, and sdpa without padding-free batching needs the offloads to fit.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
LOGD=$ROOT/logs/overnight; mkdir -p "$LOGD"
ENVN=verl_fsdp_gemma
export PATH="/home/ubuntu/miniconda3/envs/$ENVN/bin:$PATH"
GPY=/home/ubuntu/miniconda3/envs/$ENVN/bin/python
MODEL=$ROOT/checkpoints/gemma4_e4b_text
LOG=$LOGD/gemma_amazon_sglang.log
say(){ echo "[sglang $(date '+%H:%M:%S')] $*"; }

say "Amazon Beauty 2023 via SGLang"
( export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
  export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
  PY=$GPY MODEL_PATH=$MODEL \
  CKPT=$ROOT/checkpoints/amazon_multi_intent_gemma4_400step \
  EXPERIMENT_NAME=amazon_multi_intent_gemma4_400step \
  TOTAL_TRAINING_STEPS=400 SAVE_FREQ=50 \
  RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_gemma_sglang \
  bash scripts/run_amazon_multi_intent_grpo.sh \
    actor_rollout_ref.rollout.name=sglang \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.22 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192 \
    trainer.total_epochs=4 data.dataloader_num_workers=2 trainer.max_actor_ckpt_to_keep=4
) > "$LOG" 2>&1
say "exited, last step $(grep -aoE 'training/global_step:[0-9]+' "$LOG" | tail -1)"
say "parse $(grep -aoE 'parse_success/mean@1:np\.float64\([0-9.]+\)' "$LOG" | tail -1)"
