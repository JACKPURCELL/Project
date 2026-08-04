#!/usr/bin/env bash
# Merge + test-eval the two finished single-query ablations (the trained-vs-trained arm of the
# decomposition ablation on Tasks 2 and 3). Both trainers exited 0 on 2026-07-27; only FSDP shards
# exist, so each needs a CPU merge first. No trainer is up, so a GPU is a whole card here; 0.40 is
# still well under the free fraction (~0.87) that this vLLM build validates against.
set -uo pipefail
cd /home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[single-eval $(date +%H:%M:%S)] $*"; }

merge() {  # $1 = actor dir
  if ls "$1"/merged_hf/*.safetensors >/dev/null 2>&1; then say "already merged: $1/merged_hf"; return 0; fi
  say "merging $1"
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$1" --target_dir "$1/merged_hf" >> logs/single_eval_merge.log 2>&1
}

# ---- Task 2: Amazon Beauty, trained single query -----------------------------
AMZ=checkpoints/amazon_single_query_multi_400step/global_step_400/actor
merge "$AMZ"
if ls "$AMZ"/merged_hf/*.safetensors >/dev/null 2>&1; then
  export AMAZON_EMBEDDING_URL=${AMAZON_EMBEDDING_URL:-http://127.0.0.1:8001}
  say "eval Amazon trained single-query (full catalog)"
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_amazon_single_query_base.py \
    --checkpoint "$AMZ/merged_hf" --n 2000 --gpu-mem 0.40 \
    --label "Amazon trained single-query (GRPO step 400)" \
    --out reports/amazon_trained_singlequery.md > logs/amazon_trained_single_eval.log 2>&1 \
    && say "  -> reports/amazon_trained_singlequery.md" || say "  Amazon eval FAILED (see log)"
else
  say "Amazon merge produced nothing, skipping its eval"
fi

# ---- Task 3: ESCI, trained single blended query ------------------------------
ESCI=checkpoints/esci_single_query_400step/global_step_400/actor
merge "$ESCI"
if ls "$ESCI"/merged_hf/*.safetensors >/dev/null 2>&1; then
  export ESCI_EMBEDDING_URL=${ESCI_EMBEDDING_URL:-http://127.0.0.1:8001}
  export ESCI_PRODUCT_EMBEDDING_CACHE=/home/ubuntu/Project/data/processed/esci_qwen3_embedding_4b
  say "eval ESCI trained single-query (400 queries x 3 intents, full 205k catalog)"
  CUDA_VISIBLE_DEVICES=1 $PY scripts/eval_esci_multi_intent.py --mode single \
    --checkpoint "$ESCI/merged_hf" --per-intent 400 --gpu-mem 0.40 \
    --label "esci-trained-single-step400" \
    --out reports/esci_trained_single_step400.md > logs/esci_trained_single_eval.log 2>&1 \
    && say "  -> reports/esci_trained_single_step400.md" || say "  ESCI eval FAILED (see log)"
else
  say "ESCI merge produced nothing, skipping its eval"
fi
say "ALL DONE"
