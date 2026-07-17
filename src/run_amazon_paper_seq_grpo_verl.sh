#!/usr/bin/env bash
# Rec-R1-style Amazon Beauty sequential GRPO.
set -euo pipefail

PY=${PY:-/home/ubuntu/miniconda3/envs/verl2/bin/python}
PROJ=${PROJ:-/home/ubuntu/Project}
NGPU=${NGPU:-8}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}
AMAZON_PAPER_SEQ_DIR=${AMAZON_PAPER_SEQ_DIR:-$PROJ/data/processed/amazon_paper_seq_lucene_meta}
AMAZON_PAPER_LUCENE_INDEX=${AMAZON_PAPER_LUCENE_INDEX:-$AMAZON_PAPER_SEQ_DIR/lucene_index}
TRAIN_FILE=${TRAIN_FILE:-$AMAZON_PAPER_SEQ_DIR/train.parquet}
VAL_FILE=${VAL_FILE:-$AMAZON_PAPER_SEQ_DIR/val.parquet}
CKPT=${CKPT:-$PROJ/checkpoints/grpo_amazon_paper_seq_lucene_qwen3_4b_ndcg1000}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_4b_amazon_paper_seq_lucene_ndcg1000}
LOG_DIR=${LOG_DIR:-$PROJ/logs/grpo_amazon_paper_seq_lucene}
LOGGER=${LOGGER:-'["console","tensorboard","file"]'}
LOG_VAL_GENERATIONS=${LOG_VAL_GENERATIONS:-8}
TEMPERATURE=${TEMPERATURE:-0.6}
TOP_P=${TOP_P:-0.95}
TOP_K=${TOP_K:-20}
REPETITION_PENALTY=${REPETITION_PENALTY:-1.05}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
REWARD_TOPK=${REWARD_TOPK:-1000}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1890}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJ/src:${PYTHONPATH:-}"
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-$LOG_DIR/tensorboard/$EXPERIMENT_NAME}
export VERL_FILE_LOGGER_PATH=${VERL_FILE_LOGGER_PATH:-$LOG_DIR/file/${EXPERIMENT_NAME}.jsonl}
export AMAZON_PAPER_SEQ_DIR
export AMAZON_PAPER_LUCENE_INDEX
export AMAZON_PAPER_BM25_K1=${AMAZON_PAPER_BM25_K1:-1.2}
export AMAZON_PAPER_BM25_B=${AMAZON_PAPER_BM25_B:-0.75}
export JAVA_HOME=${JAVA_HOME:-/home/ubuntu/miniconda3/envs/verl2}
export JVM_PATH=${JVM_PATH:-/home/ubuntu/miniconda3/envs/verl2/lib/jvm/lib/server/libjvm.so}

mkdir -p "$CKPT" "$LOG_DIR/file" "$TENSORBOARD_DIR"

"$PY" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$TRAIN_FILE" \
  data.val_files="$VAL_FILE" \
  data.prompt_key=prompt \
  data.train_batch_size=256 \
  data.max_prompt_length=512 \
  data.max_response_length=512 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
  actor_rollout_ref.rollout.n=12 \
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
  reward.custom_reward_function.path="$PROJ/src/compute_amazon_paper_seq_reward.py" \
  reward.custom_reward_function.name=compute_score \
  +reward.custom_reward_function.reward_kwargs.reward_topk="$REWARD_TOPK" \
  +reward.custom_reward_function.reward_kwargs.lambda_format=0.03 \
  +reward.custom_reward_function.reward_kwargs.query_token_cap=100 \
  trainer.critic_warmup=0 \
  trainer.logger="$LOGGER" \
  trainer.project_name=amazon-paper-seq-rl \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.n_gpus_per_node="$NGPU" \
  trainer.nnodes=1 \
  trainer.save_freq=100 \
  trainer.test_freq=50 \
  trainer.log_val_generations="$LOG_VAL_GENERATIONS" \
  trainer.total_epochs=5 \
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
  trainer.val_before_train=True \
  trainer.default_local_dir="$CKPT" \
  "$@"
