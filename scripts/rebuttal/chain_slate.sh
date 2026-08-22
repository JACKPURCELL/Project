#!/usr/bin/env bash
# Slate pipeline: 3-step smoke, then 400 steps, from base Qwen3-4B with no SFT.
#
# total_epochs=2 because one row is now a shopper rather than a (shopper, intent) pair: the train split
# holds 10,171 shoppers, so at batch 32 an epoch is 317 steps and the launcher's default single epoch
# stopped the first attempt at 98 steps with 3,150 shoppers. Two epochs reach 400 steps and put the
# samples seen at 12,800, the same as every other run's 12,600 rows over one epoch.
#
# dataloader_num_workers is dropped from 8 to 2: these prompts are large and the 8-worker default has
# now twice had a worker killed by the host OOM killer near the end of a run.
#
# No SFT stage: on the slate prompt the base model already emits the four-key JSON on 128/128 rows
# (format 1.000, 4.00 keys, 38 words), better than the naming-SFT checkpoint (0.898, 3.87), which was
# trained to emit a single "query" key. Starting from base also avoids inheriting that checkpoint's
# copying prior, and leaves the run with no distillation of catalogue titles in it at all.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
LOGD=$ROOT/logs/slate; mkdir -p "$LOGD" "$ROOT/logs/grpo_b14_slate/stdout"
say(){ echo "[slate $(date +%H:%M:%S)] $*"; }

run(){   # steps  tag  logfile
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
  MODEL_PATH=Qwen/Qwen3-4B-Instruct-2507 \
  DATA_DIR=$ROOT/data/processed/b14_slate_grpo_balanced_400 \
  AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/b14title_qwen3_embedding_4b \
  CKPT=$ROOT/checkpoints/$2 EXPERIMENT_NAME=$2 \
  LOG_DIR=$ROOT/logs/grpo_b14_slate \
  TOTAL_TRAINING_STEPS=$1 SAVE_FREQ=50 \
  RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_b14_slate \
  bash scripts/run_slate_grpo.sh trainer.max_actor_ckpt_to_keep=2 data.max_response_length=256 \
    trainer.total_epochs=2 data.dataloader_num_workers=2 \
    > "$3" 2>&1
}

say "waiting for the GPUs..."
while pgrep -f "verl.trainer.main" >/dev/null; do sleep 60; done

if [ ! -f "$LOGD/smoke_ok" ]; then
  say "3-step smoke"
  run 3 b14_slate_smoke "$LOGD/smoke.log"
  # The two numbers that say the slate reward is live: format compliance, and how many of the four
  # guesses are distinct. A parse rate near zero or distinct stuck at 1 means stop, not continue.
  for k in parse_success format_reward distinct_guesses copied_seen retrieval_reward; do
    v=$(grep -aoE "$k/mean@1:np.float64\([0-9.]+\)" "$LOGD/smoke.log" | tail -1)
    say "smoke $k -> ${v:-missing}"
  done
  # Gate on reaching the requested steps, not on the word Traceback: ray and multiprocess print a
  # teardown AttributeError ('_thread.RLock' object has no attribute '_recursion_count') after training
  # finishes, which is harmless and tripped this gate on an otherwise clean 3-step run.
  LAST=$(grep -aoE 'training/global_step:[0-9]+' "$LOGD/smoke.log" | tail -1 | tr -dc '0-9')
  if [ "${LAST:-0}" -lt 3 ]; then
    say "smoke reached only step ${LAST:-0} of 3, see $LOGD/smoke.log"; exit 1
  fi
  say "smoke reached step $LAST"
  touch "$LOGD/smoke_ok"; rm -rf "$ROOT/checkpoints/b14_slate_smoke"
fi

say "400 steps"
run 400 b14_slate_400step "$ROOT/logs/grpo_b14_slate/stdout/run.log"
say "GRPO exited"
