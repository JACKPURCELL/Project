#!/usr/bin/env bash
# v14 end to end: train the per-intent arm, then the single-query arm, then merge both.
#
# Both arms are needed. The claim being tested is a *decomposition margin* — per-intent minus
# single-query — so training only the per-intent arm would give an absolute number with nothing to
# compare it against. They run sequentially because one run already uses all 8 GPUs (TP=2).
#
# The single arm's data is built on v7's context rather than reusing the existing single-query set:
# that set predates v7's history cap and its LONG-TERM CLICK HISTORY differs on ~18% of shared
# impressions, which would ride along inside the margin. See build_mind_v14_nocand.py.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
say(){ echo "[v14 $(date '+%m-%d %H:%M:%S')] $*"; }

mkdir -p logs/mind_v14/stdout

# The embedding server is the reward's only external dependency; without it every row scores 0 and
# the run would look like a training failure rather than a missing service.
if ! curl -s -m 5 http://127.0.0.1:8001/v1/models >/dev/null; then
  say "FATAL: embedding server on 8001 is down — reward would silently return 0 for every row"
  exit 1
fi

train_arm(){                       # $1 = arm name, $2 = data dir
  local arm="$1" data="$2"
  local exp="mind_v14_nocand_${arm}_400step"
  local done_at
  done_at=$(cat "checkpoints/${exp}/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
  if [ "${done_at:-0}" -ge 400 ]; then say "${arm} already at step ${done_at}, skipping"; return 0; fi

  say "training ${arm} (data ${data})"
  DATA_DIR="${ROOT}/data/processed/${data}" EXPERIMENT="${exp}" TOTAL_STEPS=400 \
    bash scripts/run_mind_v14_nocand.sh > "logs/mind_v14/stdout/${exp}.log" 2>&1
  local step
  step=$(cat "checkpoints/${exp}/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
  say "${arm} exited at step ${step:-0}"

  if [ "${step:-0}" -ge 300 ]; then
    local merged="checkpoints/${exp}/global_step_${step}/actor/merged_hf"
    [ -d "$merged" ] || CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
      --local_dir "checkpoints/${exp}/global_step_${step}/actor" --target_dir "$merged" \
      >> "logs/mind_v14/stdout/${exp}.log" 2>&1
    say "${arm} merged -> ${merged}"
  else
    say "${arm} did not reach step 300 — not merging, check the log"
  fi
}

train_arm intent mind_v14_nocand_intent_balanced_400
# The single arm must use the MULTI-INTENT single prompt: v7's only completed single-query
# MIND run (mind_single_query_multi_400step) uses it, while mind_single_query_400step stopped
# at step 20. A plain-single v14 arm would have no v7 counterpart, and being the weaker
# prompt it would inflate v14's margin in the direction the ablation is testing.
train_arm singlemulti mind_v14_nocand_singlemulti_balanced_400
say "ALL DONE"
