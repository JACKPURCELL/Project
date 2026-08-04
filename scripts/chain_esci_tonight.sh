#!/usr/bin/env bash
# Unattended overnight chain for the first ESCI result. Runs CONCURRENTLY with the Amazon
# single-query ablation: that job keeps all 8 GPUs (~28 GB/card), and ESCI shares GPUs 4-7 with a
# small vLLM footprint and its own Ray cluster. Nothing already running is stopped.
#
#   1. wait for the 205k product-embedding precompute to finish
#   2. zero-shot baselines: raw search query (retriever only), base per-intent, base single-query
#   3. ESCI multi-intent GRPO on GPUs 4-7
#   4. merge + test-eval the trained policy
set -uo pipefail
cd /home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"   # vllm/flashinfer need `ninja`
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export ESCI_EMBEDDING_URL="http://127.0.0.1:8001"
export ESCI_PRODUCT_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/esci_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
mkdir -p reports logs/grpo_esci_multi_intent/stdout

say() { echo "[chain $(date +%H:%M:%S)] $*"; }

# ---- 1. embeddings ---------------------------------------------------------
say "waiting for product embeddings..."
while [ ! -f data/processed/esci_qwen3_embedding_4b/meta.json ]; do
  if ! pgrep -f precompute_esci_product_embeddings >/dev/null; then
    say "FATAL: precompute exited before writing meta.json"; exit 1
  fi
  sleep 60
done
say "embeddings ready: $(tr -d '\n' < data/processed/esci_qwen3_embedding_4b/meta.json)"

# ---- 2. zero-shot baselines (GPU 7, small footprint) -----------------------
say "baseline: raw search query (retriever only, no generation)"
$PY scripts/eval_esci_multi_intent.py --mode raw --per-intent 400 \
  --label "raw-search-query" --out reports/esci_baseline_raw.md \
  > logs/esci_eval_raw.log 2>&1 && say "  -> reports/esci_baseline_raw.md" || say "  raw FAILED"

export CUDA_VISIBLE_DEVICES=7
say "baseline: base Qwen3-4B per-intent (zero-shot)"
$PY scripts/eval_esci_multi_intent.py --mode model --checkpoint Qwen/Qwen3-4B-Instruct-2507 \
  --per-intent 400 --gpu-mem 0.24 --label "base-4B-per-intent" \
  --out reports/esci_baseline_base_per_intent.md \
  > logs/esci_eval_base_per_intent.log 2>&1 && say "  -> base per-intent done" || say "  base per-intent FAILED"

say "baseline: base Qwen3-4B single blended query (zero-shot)"
$PY scripts/eval_esci_multi_intent.py --mode single --checkpoint Qwen/Qwen3-4B-Instruct-2507 \
  --per-intent 400 --gpu-mem 0.24 --label "base-4B-single-query" \
  --out reports/esci_baseline_base_single.md \
  > logs/esci_eval_base_single.log 2>&1 && say "  -> base single done" || say "  base single FAILED"
unset CUDA_VISIBLE_DEVICES

# ---- 3. train on GPUs 4-7 in a private Ray cluster -------------------------
say "launching ESCI multi-intent GRPO on GPUs 4-7"
CUDA_VISIBLE_DEVICES=4,5,6,7 NGPUS=4 GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.22} \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_esci \
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-400} \
bash scripts/run_esci_multi_intent_grpo.sh \
  > logs/grpo_esci_multi_intent/stdout/esci_multi_intent_400step.log 2>&1
say "training exited ($?)"

# ---- 4. merge + eval -------------------------------------------------------
CK=$(ls -d checkpoints/esci_multi_intent_400step/global_step_* 2>/dev/null \
     | sed 's/.*_//' | sort -n | tail -1)
if [ -n "${CK:-}" ]; then
  DIR=checkpoints/esci_multi_intent_400step/global_step_$CK/actor
  say "merging step $CK"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$DIR" --target_dir "$DIR/merged_hf" > logs/esci_merge.log 2>&1
  export CUDA_VISIBLE_DEVICES=7
  say "test-eval trained policy (step $CK)"
  $PY scripts/eval_esci_multi_intent.py --mode model --checkpoint "$DIR/merged_hf" \
    --per-intent 400 --gpu-mem 0.24 --label "esci-ours-step$CK" \
    --out "reports/esci_ours_step$CK.md" > logs/esci_eval_ours.log 2>&1 \
    && say "  -> reports/esci_ours_step$CK.md" || say "  ours eval FAILED"
else
  say "no ESCI checkpoint found, skipping eval"
fi
say "ALL DONE"
