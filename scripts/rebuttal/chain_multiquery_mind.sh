#!/usr/bin/env bash
# MultiQuery-RL on MIND: the same budget as v7, no intent taxonomy.
#
# One generation emits m=4 taxonomy-free queries on numbered lines. The four lanes each rank the
# impression pool; the round-robin fusion of those lanes is what the reward is read off, so the
# training objective is the label-free metric the paper reports. Reward weights (ndcg 0.6 /
# auc 0.4 / format 0.01), rank_topk, batch, rollout.n, lr, steps and the row set are identical to
# v7 — only the prompt and the reward's rank source change.
#
# The response holds four queries instead of one, so max_response_length (and with it max_model_len)
# is raised; everything else that could confound the comparison is held fixed.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export TOKENIZERS_PARALLELISM=false
EXP=mind_multiquery_400step
mkdir -p logs/grpo_mind_candidate_aware/stdout
say(){ echo "[mq-mind $(date '+%m-%d %H:%M:%S')] $*"; }

while pgrep -f "[m]ain_ppo" >/dev/null; do say "waiting for a trainer to clear"; sleep 120; done
curl -s -m 5 http://127.0.0.1:8001/v1/models >/dev/null || { say "embedding server is down"; exit 1; }

say "training $EXP: 400 steps, m=4 taxonomy-free queries, fused-list reward"
DATA_DIR=$ROOT/data/processed/mind_multiquery_400 \
EXPERIMENT=$EXP TOTAL_STEPS=400 SAVE_FREQ=50 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_mq_mind \
bash scripts/run_mind_v7_subcat.sh \
  reward.custom_reward_function.path="$ROOT/src/compute_multiquery_mind_reward.py" \
  +reward.custom_reward_function.reward_kwargs.m=4 \
  data.max_response_length=1024 \
  actor_rollout_ref.rollout.max_model_len=15360 \
  actor_rollout_ref.rollout.max_num_batched_tokens=15360 \
  trainer.total_epochs=1 trainer.max_actor_ckpt_to_keep=4 \
  > logs/grpo_mind_candidate_aware/stdout/${EXP}.log 2>&1
rc=$?
say "exited rc=$rc at step $(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null)"
