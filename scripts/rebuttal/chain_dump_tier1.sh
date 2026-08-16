#!/usr/bin/env bash
# Tier 0 leftovers + all of Tier 1 that needs generation.
#
# Waits for the A1 dump chain (and any trainer) to release the GPU before starting.
set -uo pipefail
ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
LOG=$ROOT/logs/rebuttal; RAW=$ROOT/results/rebuttal/raw; S=$LOG/status_dump_tier1.txt
mkdir -p "$LOG" "$RAW"; cd "$ROOT"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

CK=$ROOT/checkpoints
BASE="Qwen/Qwen3-4B-Instruct-2507"

run(){ local task=$1 arm=$2 mode=$3 ckpt=$4; shift 4
  local out="$RAW/${task}__${arm}"
  if [[ -s "$out.jsonl" ]]; then note "SKIP $task/$arm"; return; fi
  note "DUMP $task/$arm mode=$mode"
  "$PY" scripts/rebuttal/dump_artifacts.py --task "$task" --arm "$arm" --mode "$mode" \
      --checkpoint "$ckpt" --out "$out" --gpu-mem 0.35 "$@" \
      >"$LOG/dump_${task}_${arm}.log" 2>&1
  note "  rc=$? | $(grep -E 'MACRO|GATE|parse rate|complete lists' "$LOG/dump_${task}_${arm}.log" | tr '\n' ' ' | cut -c1-200)"
}

note "=== tier1 dump start (pid $$) ==="
while :; do
  n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true)
  d=$(ps -eo cmd --no-headers | grep -c "[d]ump_artifacts.py" || true)
  [[ "$n" -eq 0 && "$d" -eq 0 ]] && break; sleep 60
done

# --- the Amazon single-query baseline at its published (val-peak) step -------------------
# Step 400 is 100% truncated / 0.000 parse — the documented late-checkpoint collapse. The
# published table reads step 240, so A1 must too; step 400 stays on disk as E1's evidence.
run amazon single_trained singlemulti "$CK/amazon_single_query_multi_400step/global_step_240/actor/merged_hf"

# --- no-generation floor -----------------------------------------------------------------
run amazon concat concat "$BASE"
run mind   concat concat "$BASE"

# --- B2: temperature multi-path from the trained single-query policy (3 seeds) ------------
for s in 0 1 2; do
  run amazon "b2_t10_s$s" tempmulti "$CK/amazon_single_query_multi_400step/global_step_240/actor/merged_hf" --temperature 1.0 --seed "$s"
  run esci   "b2_t10_s$s" tempmulti "$CK/esci_single_query_400step/global_step_400/actor/merged_hf"          --temperature 1.0 --seed "$s"
  run mind   "b2_t10_s$s" tempmulti "$CK/mind_single_query_multi_400step/global_step_400/actor/merged_hf"    --temperature 1.0 --seed "$s"
done

# --- G4: taxonomy-free decomposition, zero-shot on the base model -------------------------
run amazon g4_decompose decompose "$BASE" --max-tokens 768
run esci   g4_decompose decompose "$BASE" --max-tokens 768
run mind   g4_decompose decompose "$BASE" --max-tokens 768

# --- B5: ESCI trivial pipeline (no RL) -----------------------------------------------------
run esci b5_trivial esci_trivial "$BASE"

note "=== tier1 dump done ==="
