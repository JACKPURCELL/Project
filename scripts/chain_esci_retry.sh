#!/usr/bin/env bash
# Retry of the ESCI chain after the first attempt lost GPU 7 to the concurrent MIND single-query
# eval. Waits until every GPU it needs has real headroom, then: base baselines -> GRPO -> eval.
# Never touches the Amazon single-query run, which keeps all 8 GPUs at ~28 GB/card.
set -uo pipefail
cd /home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export ESCI_EMBEDDING_URL="http://127.0.0.1:8001"
export ESCI_PRODUCT_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/esci_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
mkdir -p reports logs/grpo_esci_multi_intent/stdout

say() { echo "[retry $(date +%H:%M:%S)] $*"; }

# free MiB on the busiest of GPUs 4-7
min_free() {
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' '$1>=4 {f=$2-$3; if (m=="" || f<m) m=f} END {print int(m)}'
}

wait_for_gpus() {
  local need=$1 waited=0
  while [ "$(min_free)" -lt "$need" ]; do
    if [ $((waited % 300)) -eq 0 ]; then say "waiting for ${need} MiB free on GPUs 4-7 (now $(min_free))"; fi
    sleep 60; waited=$((waited + 60))
    if [ $waited -gt 7200 ]; then say "gave up waiting for GPU headroom"; return 1; fi
  done
  say "GPUs 4-7 have $(min_free) MiB free"
}

# ---- base-model baselines (GPU 7, needs ~22 GB) -----------------------------
if wait_for_gpus 26000; then
  export CUDA_VISIBLE_DEVICES=7
  for spec in "model:esci_baseline_base_per_intent:base-4B-per-intent" \
              "single:esci_baseline_base_single:base-4B-single-query"; do
    MODE=${spec%%:*}; REST=${spec#*:}; OUT=${REST%%:*}; LABEL=${REST#*:}
    if [ -f "reports/$OUT.md" ]; then say "$LABEL already done"; continue; fi
    say "baseline: $LABEL"
    $PY scripts/eval_esci_multi_intent.py --mode "$MODE" \
      --checkpoint Qwen/Qwen3-4B-Instruct-2507 --per-intent 400 --gpu-mem 0.24 \
      --label "$LABEL" --out "reports/$OUT.md" > "logs/esci_eval_${MODE}_base.log" 2>&1 \
      && say "  -> reports/$OUT.md" || say "  $LABEL FAILED"
  done
  unset CUDA_VISIBLE_DEVICES
fi

# ---- training (GPUs 4-7) ----------------------------------------------------
if ! wait_for_gpus 34000; then say "no GPU headroom for training, aborting"; exit 1; fi
say "launching ESCI multi-intent GRPO on GPUs 4-7"
CUDA_VISIBLE_DEVICES=4,5,6,7 NGPUS=4 GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.20} \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_esci \
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-400} \
bash scripts/run_esci_multi_intent_grpo.sh \
  > logs/grpo_esci_multi_intent/stdout/esci_multi_intent_400step.log 2>&1
say "training exited ($?)"

# ---- merge + eval ----------------------------------------------------------
STEP=$(ls -d checkpoints/esci_multi_intent_400step/global_step_* 2>/dev/null \
       | sed 's/.*_//' | sort -n | tail -1)
if [ -n "${STEP:-}" ]; then
  DIR=checkpoints/esci_multi_intent_400step/global_step_$STEP/actor
  say "merging step $STEP"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$DIR" --target_dir "$DIR/merged_hf" > logs/esci_merge.log 2>&1
  wait_for_gpus 26000
  export CUDA_VISIBLE_DEVICES=7
  say "test-eval trained policy (step $STEP)"
  $PY scripts/eval_esci_multi_intent.py --mode model --checkpoint "$DIR/merged_hf" \
    --per-intent 400 --gpu-mem 0.24 --label "esci-ours-step$STEP" \
    --out "reports/esci_ours_step$STEP.md" > logs/esci_eval_ours.log 2>&1 \
    && say "  -> reports/esci_ours_step$STEP.md" || say "  ours eval FAILED"
else
  say "no ESCI checkpoint found, skipping eval"
fi
say "ALL DONE"
