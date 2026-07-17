#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/ubuntu/Project"
VERL_ROOT="/home/ubuntu/verl"
PYTHON="/home/ubuntu/miniconda3/envs/verl_old/bin/python"
DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/data/processed/mind_semantic_grpo_b2}"
EXPERIMENT="${EXPERIMENT:-mind_semantic_qwen3_4b_userdesc_b2_100step}"
TOTAL_STEPS="${TOTAL_STEPS:-100}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-256}"
VAL_FILE="${VAL_FILE:-}"
VAL_DO_SAMPLE="${VAL_DO_SAMPLE:-False}"
VAL_TEMPERATURE="${VAL_TEMPERATURE:-0.0}"
VAL_TOP_P="${VAL_TOP_P:-1.0}"
VAL_TOP_K="${VAL_TOP_K:--1}"
SAVE_FREQ="${SAVE_FREQ:-25}"
TEST_FREQ="${TEST_FREQ:-10}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
DATA_SHUFFLE="${DATA_SHUFFLE:-True}"
NORM_ADV_BY_STD="${NORM_ADV_BY_STD:-True}"
LAMBDA_RANK_PERCENTILE="${LAMBDA_RANK_PERCENTILE:-0.0}"
LAMBDA_SEMANTIC="${LAMBDA_SEMANTIC:-0.1}"
LAMBDA_FORMAT="${LAMBDA_FORMAT:-0.02}"

train_files=("${DATA_DIR}"/train-*.parquet)
if [[ -n "${VAL_FILE}" ]]; then
  val_files=("${VAL_FILE}")
else
  val_files=("${DATA_DIR}"/val-*.parquet)
fi
if [[ ! -e "${train_files[0]}" || ! -e "${val_files[0]}" ]]; then
  echo "Missing B2 parquet shards in ${DATA_DIR}" >&2
  exit 1
fi

printf -v train_json '"%s",' "${train_files[@]}"
printf -v val_json '"%s",' "${val_files[@]}"
train_json="[${train_json%,}]"
val_json="[${val_json%,}]"

export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:${PATH}"
export PYTHONPATH="${VERL_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="${PROJECT_ROOT}/data/processed/mind_qwen3_embedding_4b"
export TENSORBOARD_DIR="${PROJECT_ROOT}/logs/grpo_mind_semantic/tensorboard/${EXPERIMENT}"
export VERL_FILE_LOGGER_PATH="${PROJECT_ROOT}/logs/grpo_mind_semantic/file/${EXPERIMENT}.jsonl"
export HYDRA_FULL_ERROR=1

mkdir -p \
  "${PROJECT_ROOT}/logs/grpo_mind_semantic/stdout" \
  "${PROJECT_ROOT}/logs/grpo_mind_semantic/file" \
  "${PROJECT_ROOT}/logs/grpo_mind_semantic/tensorboard/${EXPERIMENT}" \
  "${PROJECT_ROOT}/logs/grpo_mind_semantic/rollouts/${EXPERIMENT}" \
  "${PROJECT_ROOT}/checkpoints/${EXPERIMENT}"

exec "${PYTHON}" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  "algorithm.norm_adv_by_std_in_grpo=${NORM_ADV_BY_STD}" \
  "data.train_files=${train_json}" \
  "data.val_files=${val_json}" \
  data.prompt_key=prompt \
  "data.shuffle=${DATA_SHUFFLE}" \
  "data.train_batch_size=${TRAIN_BATCH_SIZE}" \
  data.max_prompt_length=3072 \
  data.max_response_length=384 \
  data.filter_overlong_prompts=False \
  data.truncation=error \
  "data.val_max_samples=${VAL_MAX_SAMPLES}" \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.model.path=Qwen/Qwen3-4B-Instruct-2507 \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.42 \
  actor_rollout_ref.rollout.max_model_len=4096 \
  actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
  actor_rollout_ref.rollout.max_num_seqs=32 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.enable_prefix_caching=True \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.temperature=0.7 \
  actor_rollout_ref.rollout.top_p=0.8 \
  actor_rollout_ref.rollout.top_k=20 \
  +actor_rollout_ref.rollout.repetition_penalty=1.05 \
  "actor_rollout_ref.rollout.val_kwargs.do_sample=${VAL_DO_SAMPLE}" \
  "actor_rollout_ref.rollout.val_kwargs.temperature=${VAL_TEMPERATURE}" \
  "actor_rollout_ref.rollout.val_kwargs.top_p=${VAL_TOP_P}" \
  "actor_rollout_ref.rollout.val_kwargs.top_k=${VAL_TOP_K}" \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  reward.num_workers=8 \
  reward.custom_reward_function.path="${PROJECT_ROOT}/src/compute_mind_semantic_reward.py" \
  reward.custom_reward_function.name=compute_score_single \
  reward.reward_manager.name=naive \
  +reward.custom_reward_function.reward_kwargs.rank_topk=10 \
  +reward.custom_reward_function.reward_kwargs.min_query_tokens=100 \
  +reward.custom_reward_function.reward_kwargs.max_query_tokens=250 \
  +reward.custom_reward_function.reward_kwargs.semantic_temperature=0.05 \
  +reward.custom_reward_function.reward_kwargs.hard_negative_k=3 \
  "+reward.custom_reward_function.reward_kwargs.lambda_rank_percentile=${LAMBDA_RANK_PERCENTILE}" \
  "+reward.custom_reward_function.reward_kwargs.lambda_semantic=${LAMBDA_SEMANTIC}" \
  "+reward.custom_reward_function.reward_kwargs.lambda_format=${LAMBDA_FORMAT}" \
  trainer.critic_warmup=0 \
  'trainer.logger=["console","tensorboard","file"]' \
  trainer.project_name=mind-semantic-rl \
  "trainer.experiment_name=${EXPERIMENT}" \
  trainer.n_gpus_per_node=8 \
  trainer.nnodes=1 \
  "trainer.save_freq=${SAVE_FREQ}" \
  "trainer.test_freq=${TEST_FREQ}" \
  trainer.log_val_generations=8 \
  trainer.total_epochs=3 \
  "trainer.total_training_steps=${TOTAL_STEPS}" \
  "trainer.val_before_train=${VAL_BEFORE_TRAIN}" \
  "trainer.default_local_dir=${PROJECT_ROOT}/checkpoints/${EXPERIMENT}" \
  "trainer.rollout_data_dir=${PROJECT_ROOT}/logs/grpo_mind_semantic/rollouts/${EXPERIMENT}"
