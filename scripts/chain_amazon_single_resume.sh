#!/usr/bin/env bash
# The Amazon single-query H1 ablation died at step 79 when a co-tenant eval grabbed 56 GB and OOM'd
# both trainers. Resume it (verl resume_mode=auto picks up global_step_80) — but only AFTER the ESCI
# run finishes, because ESCI is the deadline job and sharing the cards costs it ~40% of its step rate.
set -uo pipefail
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
say() { echo "[amz-resume $(date +%H:%M:%S)] $*"; }

trainers() { ps -eo cmd --no-headers | grep -c "[b]in/python -m verl.trainer.main_ppo" || true; }

waited=0
while [ "$(trainers)" -gt 0 ]; do
  [ $((waited % 1800)) -eq 0 ] && say "waiting for the ESCI trainer to exit ($(trainers) running)"
  sleep 300; waited=$((waited + 300))
  if [ $waited -gt 36000 ]; then say "waited 10h, giving up"; exit 1; fi
done
say "GPUs free, resuming Amazon single-query from its latest checkpoint"
sleep 60  # let CUDA contexts tear down

mkdir -p logs/grpo_amazon_multi_intent/stdout
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_amz_resume \
bash scripts/run_amazon_single_query_multi_grpo.sh \
  >> logs/grpo_amazon_multi_intent/stdout/amazon_single_query_multi_400step.log 2>&1
say "amazon trainer exited ($?)"
STEP=$(ls -d checkpoints/amazon_single_query_multi_400step/global_step_* 2>/dev/null | sed 's/.*_//' | sort -n | tail -1)
say "latest checkpoint: step ${STEP:-none}"
say "DONE"
