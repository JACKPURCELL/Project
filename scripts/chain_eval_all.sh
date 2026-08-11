#!/usr/bin/env bash
# Re-evaluate every arm under the REAL protocol, because the comparisons reported so far were not.
#
# What went wrong: v8/v11/v10 were compared using verl's in-training validation, which is
# `data.val_max_samples=128` -- 32 rows per intent. The protocol the paper's numbers come from is
# scripts/eval_candidate_aware_testset.py at 512/intent (2048 rows), and the two do not even agree
# on level: v7 scores 0.438 there versus 0.4220 on the 128-row val. A 0.02 delta measured on 32 rows
# per intent is not a result.
#
# --dump-rows gives per-row ndcg10 so the arms can be compared paired on identical rows
# (scripts/paired_compare.py) instead of by subtracting two means.
#
# Three things this got wrong on earlier attempts, all of which failed in under a second:
#   1. bare `python` with no environment      -> ModuleNotFoundError: mind_qwen_embedding
#   2. an absolute --test-glob                -> Path().glob rejects non-relative patterns
#   3. pointing --checkpoint at global_step_N -> that is a sharded FSDP dir, not an HF model;
#                                                it has to go through verl.model_merger first
set -uo pipefail

ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="${ROOT}/data/processed/mind_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN

LOG="${ROOT}/logs/chain"
OUT="${ROOT}/reports/protocol_eval"
S="${LOG}/status_eval.txt"
mkdir -p "${LOG}" "${OUT}"
cd "${ROOT}"                    # Path().glob(test_glob) is relative to the working directory
GLOB="data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet"

note() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${S}"; }

note "=== eval queue start (pid $$) ==="
while :; do
  # `pgrep -fc` prints 0 *and* exits non-zero on no match, which breaks `-eq`; use ps|grep -c.
  n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true)
  [[ "${n}" -eq 0 ]] && break
  sleep 300
done
note "GPUs clear"

for arm in \
  "v7:mind_candidate_aware_intent_next1_v7_subcat_400step" \
  "v8:mind_v8_aru_400step" \
  "v11:mind_v11_nostdnorm_400step" \
  "v10:mind_v10_v7reward_augment_400step" \
  "v13:mind_v13_n8_400step" ; do
  lbl=${arm%%:*}; exp=${arm##*:}
  CK="${ROOT}/checkpoints/${exp}/global_step_400/actor"
  if [[ ! -d "${CK}" ]]; then note "SKIP ${lbl}: no ${CK}"; continue; fi

  if ! ls "${CK}"/merged_hf/*.safetensors >/dev/null 2>&1; then
    note "MERGE ${lbl}"
    CUDA_VISIBLE_DEVICES="" "${PY}" -m verl.model_merger merge --backend fsdp \
      --local_dir "${CK}" --target_dir "${CK}/merged_hf" >"${LOG}/merge_${lbl}.log" 2>&1
    if ! ls "${CK}"/merged_hf/*.safetensors >/dev/null 2>&1; then
      note "  MERGE FAILED: $(tail -3 "${LOG}/merge_${lbl}.log" | tr '\n' ' ' | cut -c1-200)"
      continue
    fi
  fi

  note "EVAL ${lbl} (${exp}) @ step 400"
  "${PY}" scripts/eval_candidate_aware_testset.py \
      --checkpoint "${CK}/merged_hf" --test-glob "${GLOB}" --per-intent 512 --gpu-mem 0.35 \
      --label "${lbl}" --out "${OUT}/${lbl}.md" --dump-rows "${OUT}/${lbl}.rows.jsonl" \
      >"${LOG}/eval_${lbl}.log" 2>&1
  rc=$?
  note "  rc=${rc} -> ${OUT}/${lbl}.md"
  [[ ${rc} -ne 0 ]] && note "  FAILED: $(tail -3 "${LOG}/eval_${lbl}.log" | tr '\n' ' ' | cut -c1-220)"
done
note "=== eval queue done ==="
