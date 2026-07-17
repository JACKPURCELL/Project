#!/usr/bin/env bash
set -euo pipefail

PY=${PY:-/home/ubuntu/miniconda3/envs/verl_old/bin/python}
PROJ=${PROJ:-/home/ubuntu/Project}
NGPU=${NGPU:-8}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}
DATA_DIR=${DATA_DIR:-$PROJ/data/processed/mind_semantic_grpo}
TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/train.parquet}
VAL_FILE=${VAL_FILE:-$DATA_DIR/val.parquet}
CKPT=${CKPT:-$PROJ/checkpoints/grpo_mind_semantic_qwen3_4b}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-mind_semantic_qwen3_4b_ndcg10}
LOG_DIR=${LOG_DIR:-$PROJ/logs/grpo_mind_semantic}
LOGGER=${LOGGER:-'["console","tensorboard","file"]'}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
ROLLOUT_N=${ROLLOUT_N:-4}
ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.42}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-True}
VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-256}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJ/src:${PYTHONPATH:-}"
export MIND_EMBEDDING_URL=${MIND_EMBEDDING_URL:-http://127.0.0.1:8001}
export MIND_NEWS_EMBEDDING_CACHE=${MIND_NEWS_EMBEDDING_CACHE:-$PROJ/data/processed/mind_qwen3_embedding_4b}
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-$LOG_DIR/tensorboard/$EXPERIMENT_NAME}
export VERL_FILE_LOGGER_PATH=${VERL_FILE_LOGGER_PATH:-$LOG_DIR/file/$EXPERIMENT_NAME.jsonl}

mkdir -p "$CKPT" "$LOG_DIR/file" "$TENSORBOARD_DIR" "$LOG_DIR/rollouts/$EXPERIMENT_NAME"

shopt -s nullglob
train_shards=("$DATA_DIR"/train-*.parquet)
val_shards=("$DATA_DIR"/val-*.parquet)
if ((${#train_shards[@]})); then
  TRAIN_FILES="["
  for path in "${train_shards[@]}"; do TRAIN_FILES+="\"$path\","; done
  TRAIN_FILES="${TRAIN_FILES%,}]"
else
  TRAIN_FILES="$TRAIN_FILE"
fi
if ((${#val_shards[@]})); then
  VAL_FILES="["
  for path in "${val_shards[@]}"; do VAL_FILES+="\"$path\","; done
  VAL_FILES="${VAL_FILES%,}]"
else
  VAL_FILES="$VAL_FILE"
fi

"$PY" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$TRAIN_FILES" \
  data.val_files="$VAL_FILES" \
  data.prompt_key=prompt \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.max_prompt_length=3072 \
  data.max_response_length=384 \
  data.filter_overlong_prompts=False \
  data.truncation=error \
  data.val_max_samples="$VAL_MAX_SAMPLES" \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=5e-7 \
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
  actor_rollout_ref.rollout.max_model_len=4096 \
  actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
  actor_rollout_ref.rollout.max_num_seqs=32 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.enable_prefix_caching=True \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.temperature=0.7 \
  actor_rollout_ref.rollout.top_p=0.8 \
  actor_rollout_ref.rollout.top_k=20 \
  +actor_rollout_ref.rollout.repetition_penalty=1.05 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
  actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
  actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  reward.num_workers=8 \
  reward.custom_reward_function.path="$PROJ/src/compute_mind_semantic_reward.py" \
  reward.custom_reward_function.name=compute_score_single \
  reward.reward_manager.name=naive \
  +reward.custom_reward_function.reward_kwargs.rank_topk=10 \
  +reward.custom_reward_function.reward_kwargs.min_query_tokens=100 \
  +reward.custom_reward_function.reward_kwargs.max_query_tokens=250 \
  +reward.custom_reward_function.reward_kwargs.semantic_temperature=0.05 \
  +reward.custom_reward_function.reward_kwargs.hard_negative_k=3 \
  +reward.custom_reward_function.reward_kwargs.lambda_semantic=0.1 \
  +reward.custom_reward_function.reward_kwargs.lambda_format=0.02 \
  trainer.critic_warmup=0 \
  trainer.logger="$LOGGER" \
  trainer.project_name=mind-semantic-rl \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.n_gpus_per_node="$NGPU" \
  trainer.nnodes=1 \
  trainer.save_freq=25 \
  trainer.test_freq=10 \
  trainer.log_val_generations=8 \
  trainer.total_epochs=3 \
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
  trainer.val_before_train="$VAL_BEFORE_TRAIN" \
  trainer.default_local_dir="$CKPT" \
  trainer.rollout_data_dir="$LOG_DIR/rollouts/$EXPERIMENT_NAME" \
  "$@"
