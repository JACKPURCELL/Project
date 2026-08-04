#!/usr/bin/env bash
# Wait until the ESCI run has trained far enough (or stopped), then merge its latest checkpoint and
# run the test-set eval, so a trained number exists by morning regardless of how far 400 steps got.
set -uo pipefail
cd /home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 ESCI_EMBEDDING_URL="http://127.0.0.1:8001"
export ESCI_PRODUCT_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/esci_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
CKDIR=checkpoints/esci_multi_intent_400step
DEADLINE=${DEADLINE:-$(date -d 'today 07:30' +%s)}
# Any checkpoint beats none by morning: the run is co-tenanted at ~80 s/step, so demanding step 100
# risks the deadline branch never firing and falling through to the +1h hard stop.
MIN_STEP=${MIN_STEP:-20}
say() { echo "[watch-esci $(date +%H:%M:%S)] $*"; }

# Latest checkpoint whose actor shard is fully written (skip one being saved right now).
latest() {
  for s in $(ls -d $CKDIR/global_step_* 2>/dev/null | sed 's/.*_//' | sort -rn); do
    if compgen -G "$CKDIR/global_step_$s/actor/model_world_size_*_rank_0.pt" > /dev/null; then
      echo "$s"; return
    fi
  done
}

while :; do
  STEP=$(latest); STEP=${STEP:-0}
  # pgrep -fc prints "0" AND exits 1 when nothing matches, so `|| echo 0` used to append a second
  # line and every [ "$RUNNING" -eq 0 ] test died with "integer expected". Count with ps instead;
  # the [v] trick keeps this grep from matching itself.
  RUNNING=$(ps -eo cmd --no-headers | grep -c "[b]in/python -m verl.trainer.main_ppo" || true)
  RUNNING=${RUNNING:-0}
  NOW=$(date +%s)
  if [ "$STEP" -ge 400 ]; then say "training reached 400"; break; fi
  if [ "$RUNNING" -eq 0 ] && [ "$STEP" -gt 0 ]; then say "training stopped at step $STEP"; break; fi
  if [ "$NOW" -ge "$DEADLINE" ] && [ "$STEP" -ge "$MIN_STEP" ]; then say "deadline reached at step $STEP"; break; fi
  if [ "$NOW" -ge $((DEADLINE + 3600)) ]; then say "hard deadline, step $STEP"; break; fi
  sleep 300
done

STEP=$(latest)
[ -z "${STEP:-}" ] && { say "no checkpoint at all, nothing to eval"; exit 1; }
DIR=$CKDIR/global_step_$STEP/actor
say "merging step $STEP"
CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
  --local_dir "$DIR" --target_dir "$DIR/merged_hf" > logs/esci_merge.log 2>&1 \
  || { say "merge FAILED"; exit 1; }
export CUDA_VISIBLE_DEVICES=${EVAL_GPU:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# vllm's gpu_memory_utilization is a fraction of TOTAL device memory and it subtracts what other
# processes already hold, so on a shared card the budget must be current_usage + our own headroom
# (0.22 flat dies with "No available memory for the cache blocks" when training holds ~32%).
# HEADROOM stays small on purpose: ESCI prompts are ~560 tokens, so 7.6 GB of weights plus a few GB
# of KV cache is ample, and a bigger grab is what OOM-killed the training job at 04:29.
HEADROOM=${HEADROOM:-0.17}
for attempt in 1 2 3 4; do
  GM=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" \
       | awk -F', ' -v h="$HEADROOM" '{u=$2/$1; g=u+h; if (g>0.92) g=0.92; printf "%.2f", g}')
  say "test-eval step $STEP (attempt $attempt, gpu-mem $GM)"
  $PY scripts/eval_esci_multi_intent.py --mode model --checkpoint "$DIR/merged_hf" \
    --per-intent 400 --gpu-mem "$GM" --label "esci-ours-step$STEP" \
    --out "reports/esci_ours_step$STEP.md" > "logs/esci_eval_ours_try$attempt.log" 2>&1 \
    && { say "-> reports/esci_ours_step$STEP.md"; break; }
  say "eval failed, retry in 180s"; sleep 180
done
say "DONE"
