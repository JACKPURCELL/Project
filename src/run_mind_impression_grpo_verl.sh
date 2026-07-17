#!/usr/bin/env bash
# MIND impression-level Rec-R1-style GRPO: history -> one query -> BM25 over impression pool.
set -euo pipefail

PY=${PY:-/home/ubuntu/miniconda3/envs/verl2/bin/python}
PROJ=${PROJ:-/home/ubuntu/Project}
NGPU=${NGPU:-8}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3.5-4B}
DATA_DIR=${DATA_DIR:-$PROJ/data/processed/mind_impression_grpo_history}
TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/train.parquet}
VAL_FILE=${VAL_FILE:-$DATA_DIR/val.parquet}
CKPT=${CKPT:-$PROJ/checkpoints/grpo_mind_impression_history_qwen3_5_4b_ndcg5}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_5_4b_mind_impression_history_ndcg5}
LOG_DIR=${LOG_DIR:-$PROJ/logs/grpo_mind_impression_history}
LOGGER=${LOGGER:-'["console","tensorboard","file"]'}
LOG_VAL_GENERATIONS=${LOG_VAL_GENERATIONS:-8}
TEMPERATURE=${TEMPERATURE:-0.6}
TOP_P=${TOP_P:-0.95}
TOP_K=${TOP_K:-20}
REPETITION_PENALTY=${REPETITION_PENALTY:-1.05}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1536}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-128}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
ROLLOUT_N=${ROLLOUT_N:-2}
ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.25}
ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-2048}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-32}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-False}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
REWARD_TOPK=${REWARD_TOPK:-5}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export VLLM_USE_V1=${VLLM_USE_V1:-0}
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJ/src:${PYTHONPATH:-}"
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-$LOG_DIR/tensorboard/$EXPERIMENT_NAME}
export VERL_FILE_LOGGER_PATH=${VERL_FILE_LOGGER_PATH:-$LOG_DIR/file/${EXPERIMENT_NAME}.jsonl}

mkdir -p "$CKPT" "$LOG_DIR/file" "$TENSORBOARD_DIR"

"$PY" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$TRAIN_FILE" \
  data.val_files="$VAL_FILE" \
  data.prompt_key=prompt \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.max_prompt_length="$MAX_PROMPT_LENGTH" \
  data.max_response_length="$MAX_RESPONSE_LENGTH" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP" \
  actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_GPU_MEMORY_UTILIZATION" \
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
  actor_rollout_ref.rollout.max_num_batched_tokens="$ROLLOUT_MAX_NUM_BATCHED_TOKENS" \
  actor_rollout_ref.rollout.max_num_seqs="$ROLLOUT_MAX_NUM_SEQS" \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.temperature="$TEMPERATURE" \
  actor_rollout_ref.rollout.top_p="$TOP_P" \
  actor_rollout_ref.rollout.top_k="$TOP_K" \
  +actor_rollout_ref.rollout.repetition_penalty="$REPETITION_PENALTY" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  reward.custom_reward_function.path="$PROJ/src/compute_mind_impression_reward.py" \
  reward.custom_reward_function.name=compute_score \
  +reward.custom_reward_function.reward_kwargs.topk="$REWARD_TOPK" \
  +reward.custom_reward_function.reward_kwargs.lambda_format=0.01 \
  +reward.custom_reward_function.reward_kwargs.lambda_component=0.0 \
  +reward.custom_reward_function.reward_kwargs.query_token_cap=80 \
  trainer.critic_warmup=0 \
  trainer.logger="$LOGGER" \
  trainer.project_name=mind-impression-rl \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.n_gpus_per_node="$NGPU" \
  trainer.nnodes=1 \
  trainer.save_freq=50 \
  trainer.test_freq=25 \
  trainer.log_val_generations="$LOG_VAL_GENERATIONS" \
  trainer.total_epochs=3 \
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
  trainer.val_before_train="$VAL_BEFORE_TRAIN" \
  trainer.default_local_dir="$CKPT" \
  "$@"
