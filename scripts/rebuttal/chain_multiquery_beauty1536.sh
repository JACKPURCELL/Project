#!/usr/bin/env bash
# MultiQuery-RL on Beauty 2023, rerun with a matched per-query length budget.
#
# The first run capped the response at 1024 for m=4 queries, i.e. 256 tokens each, while the
# labelled arm gives one query a 384-token response for the same max_query_tokens=220. That
# tighter budget was not a neutral difference: length drifted into the cap around step 330
# (response_length/mean 1024.0, clip_ratio 1.0), <answer> stopped closing, and the parse rate
# fell 0.78 -> 0.20. 1536 gives each of the four lanes the same room the labelled arm gets.
#
# One generation emits m=4 taxonomy-free queries on numbered lines (common.build_multiquery_messages;
# a JSON contract was measured at 73% well-formed against 100% for lines, and under GRPO a rollout
# short of m queries scores zero, so the gap would decide the arm). The reward is the target's rank in the round-robin fusion of those four
# lanes, so the training objective is the metric the paper reports. Reward weights, rank_topk,
# batch, rollout.n, lr, steps and the row set are byte-identical to the labelled arm — only the
# prompt and the reward's rank source change.
#
# The response holds four queries instead of one, so max_response_length is raised; everything
# else that could confound the comparison is held fixed.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
EXP=amazon_multiquery_1536_400step
mkdir -p logs/grpo_multiquery/stdout
say(){ echo "[mq-b1536 $(date '+%m-%d %H:%M:%S')] $*"; }

while pgrep -f "[m]ain_ppo" >/dev/null || pgrep -f "[d]ump_artifacts.py" >/dev/null; do
  say "waiting for the GPUs to clear"; sleep 120
done
curl -s -m 5 http://127.0.0.1:8001/v1/models >/dev/null || { say "embedding server is down"; exit 1; }

say "training $EXP: 400 steps, m=4 taxonomy-free queries, fused-list reward"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
DATA_DIR=$ROOT/data/processed/amazon_multiquery_400 \
AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/amazon_qwen3_embedding_4b \
CKPT=$ROOT/checkpoints/$EXP \
EXPERIMENT_NAME=$EXP \
LOG_DIR=$ROOT/logs/grpo_multiquery \
TOTAL_TRAINING_STEPS=400 SAVE_FREQ=50 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_mq \
bash scripts/run_amazon_multi_intent_grpo.sh \
  reward.custom_reward_function.path="$ROOT/src/compute_multiquery_reward.py" \
  +reward.custom_reward_function.reward_kwargs.m=4 \
  data.max_response_length=1536 \
  actor_rollout_ref.rollout.max_num_batched_tokens=5760 \
  trainer.total_epochs=1 trainer.max_actor_ckpt_to_keep=4 \
  > logs/grpo_multiquery/stdout/${EXP}.log 2>&1
rc=$?
say "exited rc=$rc at step $(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null)"
