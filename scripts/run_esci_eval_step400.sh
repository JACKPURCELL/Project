#!/usr/bin/env bash
# Test-eval the finished ESCI policy (step 400) while the Amazon ablation is still training.
# Budget note: in this vLLM build the startup check is `free_mem >= gpu_memory_utilization * TOTAL`,
# so GM must sit BELOW free/total (not current_usage + headroom, which is what failed at 07:32).
# Free is ~27 GB/card => 0.17*79.25 = 13.5 GB: 7.6 GB weights + KV for 1536-token prompts, and it
# leaves ~14 GB of slack for the co-tenant trainer's rollout.
set -uo pipefail
cd /home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 ESCI_EMBEDDING_URL="http://127.0.0.1:8001"
export ESCI_PRODUCT_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/esci_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${EVAL_GPU:-1}
STEP=${STEP:-400}
GM=${GM:-0.17}
DIR=checkpoints/esci_multi_intent_400step/global_step_$STEP/actor/merged_hf
say() { echo "[esci-eval $(date +%H:%M:%S)] $*"; }

for attempt in 1 2 3 4 5 6; do
  FREE=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" \
         | awk -F', ' '{printf "%.2f", ($1-$2)/$1}')
  say "step $STEP attempt $attempt (gpu-mem $GM, free fraction $FREE)"
  $PY scripts/eval_esci_multi_intent.py --mode model --checkpoint "$DIR" \
    --per-intent 400 --gpu-mem "$GM" --label "esci-ours-step$STEP" \
    --out "reports/esci_ours_step$STEP.md" > "logs/esci_eval_step${STEP}_try$attempt.log" 2>&1 \
    && { say "-> reports/esci_ours_step$STEP.md"; break; }
  say "attempt $attempt failed, retry in 240s"; sleep 240
done
say "DONE"
