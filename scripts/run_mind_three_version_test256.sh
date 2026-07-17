#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ubuntu/Project"
PY="/home/ubuntu/miniconda3/envs/verl_old/bin/python"
PORT="${PORT:-8002}"
ENDPOINT="http://127.0.0.1:${PORT}"
OUT_ROOT="${ROOT}/reports/mind_three_version_test256"
LOG_ROOT="${ROOT}/logs/mind_three_version_test256"

export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:${PATH}"
export PYTHONPATH="/home/ubuntu/verl:${ROOT}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export VLLM_USE_FLASHINFER_SAMPLER=0

mkdir -p "${OUT_ROOT}" "${LOG_ROOT}"

server_pid=""
stop_server() {
  if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
    kill "${server_pid}" 2>/dev/null || true
    wait "${server_pid}" 2>/dev/null || true
  fi
  server_pid=""
}
trap stop_server EXIT INT TERM

wait_for_server() {
  local attempts=0
  until curl -fsS "${ENDPOINT}/v1/models" >/dev/null; do
    attempts=$((attempts + 1))
    if [[ "${attempts}" -ge 180 ]]; then
      echo "vLLM server failed to become ready" >&2
      return 1
    fi
    if ! kill -0 "${server_pid}" 2>/dev/null; then
      echo "vLLM server exited during startup" >&2
      return 1
    fi
    sleep 2
  done
}

evaluate_model() {
  local label="$1"
  local model_path="$2"
  local eval_path="$3"
  local server_log="${LOG_ROOT}/${label}_vllm.log"

  echo "[$(date -Is)] START ${label}"
  "${PY}" -m vllm.entrypoints.openai.api_server \
    --model "${model_path}" \
    --served-model-name qwen-grpo \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.35 \
    --max-model-len 4096 \
    --max-num-seqs 32 \
    --enforce-eager \
    --port "${PORT}" >"${server_log}" 2>&1 &
  server_pid=$!
  wait_for_server

  "${PY}" "${ROOT}/scripts/eval_mind_semantic_qwen.py" \
    --eval-path "${eval_path}" \
    --out-dir "${OUT_ROOT}/${label}/greedy" \
    --model-path "${model_path}" \
    --served-model-name qwen-grpo \
    --endpoint "${ENDPOINT}" \
    --workers 32 \
    --max-tokens 384 \
    --repetition-penalty 1.05 \
    --seed 20260714

  "${PY}" "${ROOT}/scripts/eval_mind_semantic_qwen.py" \
    --eval-path "${eval_path}" \
    --out-dir "${OUT_ROOT}/${label}/sampled" \
    --model-path "${model_path}" \
    --served-model-name qwen-grpo \
    --endpoint "${ENDPOINT}" \
    --workers 32 \
    --max-tokens 384 \
    --do-sample \
    --temperature 0.7 \
    --top-p 0.8 \
    --top-k 20 \
    --min-p 0.0 \
    --repetition-penalty 1.05 \
    --seed 20260714

  stop_server
  echo "[$(date -Is)] DONE ${label}"
}

OLD_TEST="${ROOT}/data/processed/mind_semantic_common_test_256/old_prompt_test_256.parquet"
NEW_TEST="${ROOT}/data/processed/mind_semantic_common_test_256/intent_causal_test_256.parquet"

evaluate_model \
  old_v3_step375_best_last \
  "${ROOT}/checkpoints/grpo_mind_semantic_qwen3_4b_ndcg10_v3/global_step_375/actor_merged_hf" \
  "${OLD_TEST}"
evaluate_model \
  causal_v1_step350_best_last \
  "${ROOT}/checkpoints/mind_semantic_qwen3_4b_intent_causal_400step/global_step_350/actor_merged_hf" \
  "${NEW_TEST}"
evaluate_model \
  reward_v2_step125_best \
  "${ROOT}/checkpoints/mind_semantic_qwen3_4b_intent_causal_reward_v2_400step/global_step_125/actor_merged_hf" \
  "${NEW_TEST}"
evaluate_model \
  reward_v2_step375_last \
  "${ROOT}/checkpoints/mind_semantic_qwen3_4b_intent_causal_reward_v2_400step/global_step_375/actor_merged_hf" \
  "${NEW_TEST}"

echo "[$(date -Is)] ALL EVALUATIONS COMPLETE"
