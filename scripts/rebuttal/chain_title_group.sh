#!/usr/bin/env bash
# The point-at pipeline with the slate reward: 3-step smoke, then 400 steps.
#
# Starts from the naming SFT policy already on disk (checkpoints/b14_title_sft_merged, 6,430 steps,
# train loss 4.04 -> 0.31), so nothing is retrained here. What changed against the per-row run that was
# stopped at step 44:
#   data    12,600 rows = 3,150 shoppers x 4 adjacent lanes sharing one target, sorted by shopper
#           (per-intent sampling left 5,677 of 8,856 shoppers with a single lane, so a slate reward had
#           no slate; inference always runs all four lanes, so this also removes a train/serve gap)
#   reward  each lane is paid its marginal contribution to the zmax-fused list, verified offline:
#           four lanes all copying the last purchase score marginal 0.0000, and when one lane names the
#           target it takes 0.6309 against 0.0711 for the free riders
#   manager batch, so a shopper's lanes are scored together
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
LOGD=$ROOT/logs/title_group; mkdir -p "$LOGD" "$ROOT/logs/grpo_b14_titlegroup/stdout"
say(){ echo "[tgroup $(date +%H:%M:%S)] $*"; }

run(){   # steps  ckpt-tag  logfile
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
  MODEL_PATH=$ROOT/checkpoints/b14_title_sft_merged \
  DATA_DIR=$ROOT/data/processed/b14_title_multi_intent_balanced_400 \
  AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/b14title_qwen3_embedding_4b \
  CKPT=$ROOT/checkpoints/$2 EXPERIMENT_NAME=$2 \
  LOG_DIR=$ROOT/logs/grpo_b14_titlegroup \
  TOTAL_TRAINING_STEPS=$1 SAVE_FREQ=50 \
  RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_b14_tgroup \
  bash scripts/run_title_group_grpo.sh trainer.max_actor_ckpt_to_keep=2 data.max_response_length=192 \
    > "$3" 2>&1
}

say "waiting for the GPUs..."
while pgrep -f "verl.trainer.main" >/dev/null || pgrep -f "slate_budget_eval" >/dev/null; do sleep 60; done

# Smoke first: the batch reward has to see complete slates, and group_lanes is the number that says so.
# A silent fall back to per-lane scoring would look like a healthy run and teach nothing new.
if [ ! -f "$LOGD/smoke_ok" ]; then
  say "3-step smoke"
  run 3 b14_titlegroup_smoke "$LOGD/smoke.log"
  GL=$(grep -aoE 'group_lanes[^0-9]*([0-9.]+)' "$LOGD/smoke.log" | tail -1)
  say "smoke group_lanes: ${GL:-not found}"
  if grep -aq 'unexpected row layout' "$LOGD/smoke.log"; then
    say "layout check FAILED - the batch reward fell back to per-lane. Stopping."; exit 1
  fi
  grep -aoE 'marginal_ndcg[^0-9]*[0-9.]+' "$LOGD/smoke.log" | tail -2
  touch "$LOGD/smoke_ok"; rm -rf "$ROOT/checkpoints/b14_titlegroup_smoke"
fi

say "400 steps"
run 400 b14_titlegroup_400step "$ROOT/logs/grpo_b14_titlegroup/stdout/run.log"
say "GRPO exited"
