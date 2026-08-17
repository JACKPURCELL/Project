#!/usr/bin/env bash
# v14: MIND with the impression's candidate list REMOVED from the input.
#
# v7 hands the model the ~36 candidate articles, with the answer among them — 52% of the prompt's
# characters. That makes MIND's task "pick one of these and describe it" while every other dataset
# in the paper asks the model to infer a target it cannot see. v14 removes the block and rewrites
# the framing to match (src/mind_candidate_aware_intent_prompt.py, the *_V14 templates): six
# sentences in v7 point at the candidates, including one that tells the model to ground every
# detail in them, which would be unsatisfiable and an invitation to hallucinate.
#
# The reward is UNCHANGED and reused byte-for-byte, including the weights: retrieval still ranks
# inside the same impression pool because compute_score reads ground_truth["candidate_items"],
# never the prompt. Everything else below (lr, KL, adv normalisation, rollout.n, reward kwargs) is
# identical to run_mind_v7_subcat.sh on purpose, so the only variable is the input.
#
# Only the length budget moved: measured p99 7,273 / max 7,545 tokens vs v7's 13,275, so
# max_prompt_length 14336 -> 8192. Note `data.truncation=error` — an under-set cap crashes the run
# rather than truncating, so this is sized above the measured maximum, not above the p99.
#
# To roll back: use run_mind_v7_subcat.sh. Nothing in v7's data, prompts or reward was modified.
set -euo pipefail

PROJECT_ROOT="/home/ubuntu/Project"
VERL_ROOT="/home/ubuntu/verl"
PYTHON_BIN="/home/ubuntu/miniconda3/envs/verl_old/bin/python"
DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/data/processed/mind_v14_nocand_intent_balanced_400}"
EXPERIMENT="${EXPERIMENT:-mind_v14_nocand_intent_400step}"
TOTAL_STEPS="${TOTAL_STEPS:-400}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
SAVE_FREQ="${SAVE_FREQ:-20}"
TEST_FREQ="${TEST_FREQ:-10}"

train_files=("${DATA_DIR}"/train-*.parquet)
val_files=("${DATA_DIR}"/val-*.parquet)
if [[ ! -e "${train_files[0]}" || ! -e "${val_files[0]}" ]]; then
  echo "Missing balanced per-intent parquet files in ${DATA_DIR}" >&2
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
export TENSORBOARD_DIR="${PROJECT_ROOT}/logs/grpo_mind_candidate_aware/tensorboard/${EXPERIMENT}"
export VERL_FILE_LOGGER_PATH="${PROJECT_ROOT}/logs/grpo_mind_candidate_aware/file/${EXPERIMENT}.jsonl"
export HYDRA_FULL_ERROR=1

mkdir -p \
  "${PROJECT_ROOT}/logs/grpo_mind_candidate_aware/stdout" \
  "${PROJECT_ROOT}/logs/grpo_mind_candidate_aware/file" \
  "${PROJECT_ROOT}/logs/grpo_mind_candidate_aware/tensorboard/${EXPERIMENT}" \
  "${PROJECT_ROOT}/logs/grpo_mind_candidate_aware/rollouts/${EXPERIMENT}" \
  "${PROJECT_ROOT}/checkpoints/${EXPERIMENT}"

exec "${PYTHON_BIN}" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  algorithm.norm_adv_by_std_in_grpo=True \
  "data.train_files=${train_json}" \
  "data.val_files=${val_json}" \
  data.prompt_key=prompt \
  data.shuffle=False \
  "data.train_batch_size=${TRAIN_BATCH_SIZE}" \
  data.max_prompt_length=8192 \
  data.max_response_length=384 \
  data.filter_overlong_prompts=False \
  data.truncation=error \
  data.val_max_samples=128 \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.model.path=Qwen/Qwen3-4B-Instruct-2507 \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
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
  actor_rollout_ref.rollout.max_model_len=8704 \
  actor_rollout_ref.rollout.max_num_batched_tokens=8704 \
  actor_rollout_ref.rollout.max_num_seqs=16 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.enable_prefix_caching=True \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.rollout.top_k=-1 \
  +actor_rollout_ref.rollout.repetition_penalty=1.0 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
  actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
  actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  reward.num_workers=8 \
  reward.custom_reward_function.path="${PROJECT_ROOT}/src/compute_mind_candidate_aware_intent_reward.py" \
  reward.custom_reward_function.name=compute_score_single \
  reward.reward_manager.name=naive \
  +reward.custom_reward_function.reward_kwargs.rank_topk=10 \
  +reward.custom_reward_function.reward_kwargs.max_query_tokens=220 \
  +reward.custom_reward_function.reward_kwargs.semantic_temperature=0.05 \
  +reward.custom_reward_function.reward_kwargs.hard_negative_k=5 \
  +reward.custom_reward_function.reward_kwargs.ndcg_weight=0.6 \
  +reward.custom_reward_function.reward_kwargs.semantic_weight=0.0 \
  +reward.custom_reward_function.reward_kwargs.auc_weight=0.4 \
  +reward.custom_reward_function.reward_kwargs.format_weight=0.01 \
  trainer.critic_warmup=0 \
  'trainer.logger=["console","tensorboard","file"]' \
  trainer.project_name=mind-candidate-aware-intent-rl \
  "trainer.experiment_name=${EXPERIMENT}" \
  trainer.n_gpus_per_node=8 \
  trainer.nnodes=1 \
  "trainer.save_freq=${SAVE_FREQ}" \
  "trainer.test_freq=${TEST_FREQ}" \
  trainer.log_val_generations=8 \
  trainer.total_epochs=3 \
  "trainer.total_training_steps=${TOTAL_STEPS}" \
  trainer.val_before_train=True \
  "trainer.default_local_dir=${PROJECT_ROOT}/checkpoints/${EXPERIMENT}" \
  "trainer.rollout_data_dir=${PROJECT_ROOT}/logs/grpo_mind_candidate_aware/rollouts/${EXPERIMENT}"
