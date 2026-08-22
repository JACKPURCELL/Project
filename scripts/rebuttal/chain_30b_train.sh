#!/usr/bin/env bash
# GRPO on Qwen3-30B-A3B: Steam first, then MIND. Smoke test before each full run.
#
# The 30B is a 128-expert MoE (30.5B total, 3B active). Three things it needs that the 4B does not:
#   * optimizer offload. AdamW over 30.5B params is ~366GB of fp32 state; the box has 1.1TB of RAM,
#     so it goes to CPU. Params are offloaded too, which frees the GPUs during rollout.
#   * a smaller micro-batch (1, not 2) and TP=4 for the rollout engine.
#   * bounded rollout concurrency. run_amazon_multi_intent_grpo.sh already sets max_num_seqs=32,
#     which is well under the few-hundred threshold where this MoE starts running away into the
#     token cap (measured: 0/128 rows hit the cap, 448/512 did). Do not raise it for this model.
#
# The smoke run is three steps and exists to measure seconds/step and peak memory before committing
# to 400. A 30B MoE under FSDP is not something this repo has run before, and the failure modes
# (OOM at the first optimizer step, expert-sharding hangs) all show up inside three steps.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export HF_HUB_OFFLINE=1
CK30=Qwen/Qwen3-30B-A3B-Instruct-2507
say(){ echo "[30b-train $(date '+%m-%d %H:%M:%S')] $*"; }

if ! curl -s -m 5 http://127.0.0.1:8001/v1/models >/dev/null; then
  say "FATAL: embedding server down — every reward would be 0"; exit 1
fi

run(){   # prefix, steps, experiment suffix
  local pfx="$1" steps="$2" tag="$3"
  local exp="${pfx}_30b_${tag}"
  mkdir -p "logs/grpo_${pfx}30b/stdout"
  say "=== ${exp}: ${steps} steps ==="
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 \
  MODEL_PATH="$CK30" \
  DATA_DIR="$ROOT/data/processed/${pfx}_multi_intent_balanced_400" \
  AMAZON_PRODUCT_EMBEDDING_CACHE="$ROOT/data/processed/${pfx}_qwen3_embedding_4b" \
  CKPT="$ROOT/checkpoints/${exp}" \
  EXPERIMENT_NAME="${exp}" \
  LOG_DIR="$ROOT/logs/grpo_${pfx}30b" \
  TOTAL_TRAINING_STEPS="$steps" SAVE_FREQ=50 \
  RAY_ADDRESS=local RAY_TMPDIR="/tmp/ray_${pfx}30b" \
  bash scripts/run_amazon_multi_intent_grpo.sh \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.40 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    trainer.max_actor_ckpt_to_keep=2 \
    > "logs/grpo_${pfx}30b/stdout/${exp}.log" 2>&1
  local rc=$? last
  last=$(cat "checkpoints/${exp}/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
  say "${exp} exited rc=${rc}, checkpoint at step ${last:-0}"
  return $rc
}

say "SMOKE: Steam, 3 steps"
run st 3 smoke
if ! grep -qaE "step:[0-9]+ - " logs/grpo_st30b/stdout/st_30b_smoke.log 2>/dev/null; then
  say "FATAL: smoke produced no training step — see logs/grpo_st30b/stdout/st_30b_smoke.log"
  exit 1
fi
tr '\r' '\n' < logs/grpo_st30b/stdout/st_30b_smoke.log | grep -aoE "perf/time_per_step:[0-9.]+" | tail -2 | while read -r l; do say "  $l"; done
say "smoke OK — starting the full Steam run"
run st 400 400step
say "Steam done; starting MIND"

# MIND has its own launcher (different data, reward weights and prompt set), so it cannot reuse
# run() above. Same three 30B adjustments, applied as overrides.
run_mind(){
  local steps="$1" tag="$2" exp="mind_30b_${tag}"
  mkdir -p logs/grpo_mind30b/stdout
  say "=== ${exp}: ${steps} steps ==="
  MODEL_PATH="$CK30" \
  DATA_DIR="$ROOT/data/processed/mind_candidate_aware_intent_next1_v7_balanced_400" \
  EXPERIMENT="${exp}" TOTAL_STEPS="$steps" \
  bash scripts/run_mind_v7_subcat.sh \
    actor_rollout_ref.model.path="$CK30" \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.40 \
    actor_rollout_ref.rollout.max_num_seqs=32 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    trainer.max_actor_ckpt_to_keep=2 \
    > "logs/grpo_mind30b/stdout/${exp}.log" 2>&1
  local rc=$? last
  last=$(cat "checkpoints/${exp}/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
  say "${exp} exited rc=${rc}, checkpoint at step ${last:-0}"
  return $rc
}

say "SMOKE: MIND, 3 steps"
run_mind 3 smoke
if ! grep -qaE "step:[0-9]+ - " logs/grpo_mind30b/stdout/mind_30b_smoke.log 2>/dev/null; then
  say "FATAL: MIND smoke produced no training step"; exit 1
fi
say "MIND smoke OK — starting the full run"
run_mind 400 400step
say "ALL DONE"
