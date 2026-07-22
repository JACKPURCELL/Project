#!/usr/bin/env bash
# Wait for single-query training to finish, merge its final checkpoint, then run the A2
# ablation eval (single vs multi-intent v5, same口径). Unattended.
set -uo pipefail
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/mind_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python

SCK=checkpoints/mind_single_query_400step
V5=checkpoints/mind_candidate_aware_intent_next1_session_v5_400step/global_step_400/actor/merged_hf

echo "[watch] waiting for single-query training..."
while true; do
  running=$(ps aux | grep 'main_ppo' | grep -v grep | wc -l)
  if [ "$running" -eq 0 ] && { [ -d "$SCK/global_step_400" ] || [ -d "$SCK/global_step_380" ]; }; then break; fi
  sleep 120
done
STEP=400; [ -d "$SCK/global_step_400" ] || STEP=380
echo "[watch] training done, using step $STEP"

SACT=$SCK/global_step_$STEP/actor
if ! ls $SACT/merged_hf/*.safetensors >/dev/null 2>&1; then
  echo "[watch] merging single step $STEP..."
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$SACT" --target_dir "$SACT/merged_hf" >> logs/watch_single_merge.log 2>&1
fi

echo "[watch] running A2 eval (single vs v5)..."
$PY scripts/eval_a2_single_vs_multi.py \
  --single-ckpt "$SACT/merged_hf" --multi-ckpt "$V5" \
  --max-impr 1500 --gpu-mem 0.40 \
  --out reports/mind_a2_single_vs_multi.md >> logs/watch_single_eval.log 2>&1
echo "[watch] ALL DONE -> reports/mind_a2_single_vs_multi.md"
