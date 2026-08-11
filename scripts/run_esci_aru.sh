#!/usr/bin/env bash
# ESCI (Amazon Shopping Queries) multi-intent GRPO. Human-labelled intents (Exact / Substitute /
# Complement), full-catalog retrieval over the 205k embedded ESCI products, frozen
# Qwen3-Embedding-4B retriever. Reward: 0.6*NDCG@500 + 0.4*global-rank + 0.02*format, where the
# positives for intent i are only the products humans labelled with relation i (the other
# relations' products stay in the pool as hard negatives).
set -euo pipefail

PY=${PY:-/home/ubuntu/miniconda3/envs/verl_old/bin/python}
PROJ=${PROJ:-/home/ubuntu/Project}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}
DATA_DIR=${DATA_DIR:-$PROJ/data/processed/esci_multi_intent_balanced_400}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-esci_multi_intent_aru_400step}
# CKPT must follow EXPERIMENT_NAME. It did not: this script inherited a hard-coded path to
# the BASELINE checkpoint dir, so renaming the experiment moved the logs but not the
# checkpoints. With resume_mode=auto the run then found the baseline's global_step_400,
# declared training complete in 0 seconds, ran one validation and exited rc=0 -- and had it
# trained even one step it would have overwritten the baseline instead.
CKPT=${CKPT:-$PROJ/checkpoints/$EXPERIMENT_NAME}
LOG_DIR=${LOG_DIR:-$PROJ/logs/grpo_esci_multi_intent}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-400}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-48}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-24}
ROLLOUT_N=${ROLLOUT_N:-4}
VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-96}
SAVE_FREQ=${SAVE_FREQ:-20}
REWARD_FN=${REWARD_FN:-compute_score}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NGPUS=${NGPUS:-8}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.42}
# offload knobs: needed when sharing GPUs with another training job
PARAM_OFFLOAD=${PARAM_OFFLOAD:-False}
OPTIM_OFFLOAD=${OPTIM_OFFLOAD:-False}
MICRO_BSZ=${MICRO_BSZ:-2}
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONPATH="$PROJ/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export ESCI_EMBEDDING_URL=${ESCI_EMBEDDING_URL:-http://127.0.0.1:8001}
export ESCI_PRODUCT_EMBEDDING_CACHE=${ESCI_PRODUCT_EMBEDDING_CACHE:-$PROJ/data/processed/esci_qwen3_embedding_4b}
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-$LOG_DIR/tensorboard/$EXPERIMENT_NAME}
export VERL_FILE_LOGGER_PATH=${VERL_FILE_LOGGER_PATH:-$LOG_DIR/file/$EXPERIMENT_NAME.jsonl}

mkdir -p "$CKPT" "$LOG_DIR/file" "$TENSORBOARD_DIR" "$LOG_DIR/rollouts/$EXPERIMENT_NAME" "$LOG_DIR/stdout"

"$PY" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  algorithm.norm_adv_by_std_in_grpo=True \
  data.train_files="$DATA_DIR/train-00000.parquet" \
  data.val_files="$DATA_DIR/val-00000.parquet" \
  data.prompt_key=prompt \
  data.shuffle=False \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.max_prompt_length=1024 \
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
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$MICRO_BSZ" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.fsdp_config.param_offload="$PARAM_OFFLOAD" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OPTIM_OFFLOAD" \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEM_UTIL" \
  actor_rollout_ref.rollout.max_model_len=1536 \
  actor_rollout_ref.rollout.max_num_batched_tokens=1536 \
  actor_rollout_ref.rollout.max_num_seqs=48 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.enable_prefix_caching=True \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.rollout.top_k=-1 \
  +actor_rollout_ref.rollout.repetition_penalty=1.0 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
  actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
  actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$MICRO_BSZ" \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$MICRO_BSZ" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  reward.num_workers=8 \
  reward.custom_reward_function.path="$PROJ/src/compute_esci_multi_intent_reward.py" \
  reward.custom_reward_function.name="$REWARD_FN" \
  reward.reward_manager.name=naive \
  +reward.custom_reward_function.reward_kwargs.rank_topk=500 \
  +reward.custom_reward_function.reward_kwargs.max_query_tokens=220 \
  +reward.custom_reward_function.reward_kwargs.ndcg_weight=0.6 \
  +reward.custom_reward_function.reward_kwargs.auc_weight=0.4 \
  +reward.custom_reward_function.reward_kwargs.utility=anchored \
  +reward.custom_reward_function.reward_kwargs.anchors=esci \
  +reward.custom_reward_function.reward_kwargs.format_weight=0.02 \
  trainer.critic_warmup=0 \
  trainer.logger='["console","tensorboard","file"]' \
  trainer.project_name=esci-multi-intent-rl \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.n_gpus_per_node="$NGPUS" \
  trainer.nnodes=1 \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.test_freq=10 \
  trainer.log_val_generations=8 \
  trainer.total_epochs=1 \
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
  trainer.val_before_train=True \
  trainer.default_local_dir="$CKPT" \
  trainer.rollout_data_dir="$LOG_DIR/rollouts/$EXPERIMENT_NAME" \
  "$@"
