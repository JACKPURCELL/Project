#!/usr/bin/env bash
# H1 ablation on ESCI: same GRPO recipe, one blended query for all three intents.
# Serialized after the Amazon single-query run, because sharing 8 cards costs each job ~40% of its
# step rate and there is no free card while a trainer is up.
set -uo pipefail
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
say() { echo "[esci-single $(date +%H:%M:%S)] $*"; }
trainers() { ps -eo cmd --no-headers | grep -c "[b]in/python -m verl.trainer.main_ppo" || true; }

waited=0
while [ "$(trainers)" -gt 0 ]; do
  [ $((waited % 1800)) -eq 0 ] && say "waiting for the Amazon trainer to exit ($(trainers) running)"
  sleep 300; waited=$((waited + 300))
  if [ $waited -gt 43200 ]; then say "waited 12h, giving up"; exit 1; fi
done
say "GPUs free, launching the ESCI single-query ablation"
sleep 60  # let CUDA contexts tear down

mkdir -p logs/grpo_esci_multi_intent/stdout
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_esci_single \
bash scripts/run_esci_single_query_grpo.sh \
  >> logs/grpo_esci_multi_intent/stdout/esci_single_query_400step.log 2>&1
say "trainer exited ($?)"
STEP=$(ls -d checkpoints/esci_single_query_400step/global_step_* 2>/dev/null | sed 's/.*_//' | sort -n | tail -1)
say "latest checkpoint: step ${STEP:-none}"
say "DONE"
