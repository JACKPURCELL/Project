#!/usr/bin/env bash
# Unattended chain: wait until v6 training AND its auto-eval fully finish (GPU free),
# then launch Amazon multi-intent training. Also sets up an Amazon eval watcher after.
set -uo pipefail
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
LOG=logs/chain_amazon.log
echo "[chain] $(date) waiting for v6 training+eval to finish..." > $LOG

# 1) wait for v6 main_ppo to be gone (training done) AND v6 eval report written (eval done)
V6_REPORT=reports/testset_v6_step400.md
while true; do
  ppo=$(ps aux | grep 'main_ppo' | grep -v grep | wc -l)
  evalproc=$(ps aux | grep -E 'eval_candidate_aware_testset|watch_v6' | grep -v grep | wc -l)
  # v6 done when: no ppo training running, no v6 eval running, and a v6 report exists
  if [ "$ppo" -eq 0 ] && [ "$evalproc" -eq 0 ] && [ -f "$V6_REPORT" ]; then
    echo "[chain] $(date) v6 fully done (report present, no gpu procs)" >> $LOG
    break
  fi
  sleep 120
done

# 2) extra safety: wait for GPU memory to drain
for i in $(seq 1 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
  [ "$used" -lt 15000 ] && break
  sleep 20
done
echo "[chain] $(date) GPU free, launching Amazon multi-intent training" >> $LOG

# 3) launch Amazon training in a tmux session
tmux new-session -d -s amazon_mi_chain \
  'bash scripts/run_amazon_multi_intent_grpo.sh 2>&1 | tee -a logs/grpo_amazon_multi_intent/stdout_amazon_multi_intent_400step.log'
mkdir -p logs/grpo_amazon_multi_intent
echo "[chain] $(date) Amazon training launched in tmux amazon_mi_chain" >> $LOG

# 4) after Amazon training finishes, merge + eval the val-peak & final checkpoints
CKDIR=checkpoints/amazon_multi_intent_400step
FILELOG=logs/grpo_amazon_multi_intent/file/amazon_multi_intent_400step.jsonl
sleep 300  # let it start
while true; do
  ppo=$(ps aux | grep 'main_ppo' | grep -v grep | wc -l)
  if [ "$ppo" -eq 0 ] && { [ -d "$CKDIR/global_step_400" ] || [ -d "$CKDIR/global_step_380" ]; }; then break; fi
  sleep 120
done
echo "[chain] $(date) Amazon training done" >> $LOG

STEP=400; [ -d "$CKDIR/global_step_400" ] || STEP=380
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export AMAZON_EMBEDDING_URL="http://127.0.0.1:8001"
export AMAZON_PRODUCT_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/amazon_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=$CKDIR/global_step_$STEP/actor
if ! ls $CK/merged_hf/*.safetensors >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$CK" --target_dir "$CK/merged_hf" >> logs/chain_amazon_merge.log 2>&1
fi
echo "[chain] $(date) merged Amazon step $STEP -> $CK/merged_hf. Eval script TODO by user." >> $LOG
echo "[chain] ALL DONE" >> $LOG
