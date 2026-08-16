#!/usr/bin/env bash
# §0: persist the A1 intermediate artefacts for every arm on every task.
#
# Serialised on purpose — one vLLM instance at a time shares the box with the TP=8 embedding
# server (10.5 GiB/GPU) that every retrieval call goes through.
set -uo pipefail
ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
LOG=$ROOT/logs/rebuttal; RAW=$ROOT/results/rebuttal/raw; S=$LOG/status_dump_a1.txt
mkdir -p "$LOG" "$RAW"; cd "$ROOT"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

CK=$ROOT/checkpoints
BASE="Qwen/Qwen3-4B-Instruct-2507"

run(){  # task arm mode checkpoint expect_macro extra...
  local task=$1 arm=$2 mode=$3 ckpt=$4 exp=$5; shift 5
  local out="$RAW/${task}__${arm}"
  if [[ -s "$out.jsonl" ]]; then note "SKIP $task/$arm (exists)"; return; fi
  note "DUMP $task/$arm mode=$mode"
  "$PY" scripts/rebuttal/dump_artifacts.py --task "$task" --arm "$arm" --mode "$mode" \
      --checkpoint "$ckpt" --out "$out" --expect-macro "$exp" "$@" \
      >"$LOG/dump_${task}_${arm}.log" 2>&1
  local rc=$?
  note "  rc=$rc | $(grep -E 'MACRO|GATE|parse rate' "$LOG/dump_${task}_${arm}.log" | tr '\n' ' ' | cut -c1-220)"
}

note "=== A1 artefact dump start (pid $$) ==="
while :; do n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true); [[ "$n" -eq 0 ]] && break; sleep 120; done

# --- Amazon Beauty (44k catalog, 512/intent) ---
run amazon intentq       perintent   "$CK/amazon_multi_intent_400step/global_step_400/actor/merged_hf"        0.0390 --gpu-mem 0.35
run amazon base_perintent perintent  "$BASE"                                                                  0      --gpu-mem 0.35
run amazon single_trained singlemulti "$CK/amazon_single_query_multi_400step/global_step_400/actor/merged_hf" 0      --gpu-mem 0.35
run amazon base_single    singlemulti "$BASE"                                                                 0      --gpu-mem 0.35

# --- ESCI (205k catalog, 400 queries x 3 relations) ---
run esci intentq        perintent   "$CK/esci_multi_intent_400step/global_step_400/actor/merged_hf"  0.2644 --gpu-mem 0.35
run esci raw            raw         "$BASE"                                                          0.2531 --gpu-mem 0.35
run esci single_trained singlemulti "$CK/esci_single_query_400step/global_step_400/actor/merged_hf"   0.2290 --gpu-mem 0.35
run esci base_perintent perintent   "$BASE"                                                          0      --gpu-mem 0.35
run esci base_single    singlemulti "$BASE"                                                          0      --gpu-mem 0.35

# --- MIND (39-item impression pool, 512/intent; long prompts, slowest) ---
run mind intentq        perintent   "$CK/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf" 0.4378 --gpu-mem 0.35
run mind base_perintent perintent   "$BASE"                                                                                  0      --gpu-mem 0.35
run mind single_trained singlemulti "$CK/mind_single_query_multi_400step/global_step_400/actor/merged_hf"                     0      --gpu-mem 0.35
run mind base_single    singlemulti "$BASE"                                                                                  0      --gpu-mem 0.35

note "=== A1 artefact dump done ==="
