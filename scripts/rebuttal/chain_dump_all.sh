#!/usr/bin/env bash
# One queue for every artefact dump the rebuttal needs, in priority order.
#
# Arms already on disk are skipped, so this is safe to re-run after an interruption.
#
# MIND runs with tensor_model_parallel_size=4: its prompts carry a 39-article candidate pool
# (~5k tokens each), and at TP=1 one arm was pacing at 75 minutes. The GPUs are otherwise idle —
# only the TP=8 embedding server is resident (10.5 GiB each), so the KV budget below leaves it
# room. Amazon and ESCI prompts are short enough that TP=1 already saturates.
set -uo pipefail
ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
LOG=$ROOT/logs/rebuttal; RAW=$ROOT/results/rebuttal/raw; S=$LOG/status_dump_all.txt
mkdir -p "$LOG" "$RAW"; cd "$ROOT"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

CK=$ROOT/checkpoints
BASE="Qwen/Qwen3-4B-Instruct-2507"
AMZ_SQ=$CK/amazon_single_query_multi_400step/global_step_240/actor/merged_hf   # published val-peak
MND_SQ=$CK/mind_single_query_multi_400step/global_step_400/actor/merged_hf
ESC_SQ=$CK/esci_single_query_400step/global_step_400/actor/merged_hf

run(){ local task=$1 arm=$2 mode=$3 ckpt=$4; shift 4
  local out="$RAW/${task}__${arm}"
  if [[ -s "$out.jsonl" ]]; then note "SKIP $task/$arm"; return; fi
  local extra=(); [[ "$task" == "mind" ]] && extra=(--tp 4 --gpu-mem 0.45) || extra=(--gpu-mem 0.35)
  note "DUMP $task/$arm mode=$mode"
  "$PY" scripts/rebuttal/dump_artifacts.py --task "$task" --arm "$arm" --mode "$mode" \
      --checkpoint "$ckpt" --out "$out" "${extra[@]}" "$@" \
      >"$LOG/dump_${task}_${arm}.log" 2>&1
  note "  rc=$? | $(grep -E 'MACRO|GATE|parse rate|complete lists|trivial pipeline' "$LOG/dump_${task}_${arm}.log" | tr '\n' ' ' | cut -c1-200)"
}

note "=== dump-all start (pid $$) ==="
while :; do n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true); [[ "$n" -eq 0 ]] && break; sleep 120; done

# ---- P0: everything A1 needs -------------------------------------------------------------
run mind intentq        perintent   "$CK/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf" --expect-macro 0.4378
run mind single_trained singlemulti "$MND_SQ"
run mind base_perintent perintent   "$BASE"
run mind base_single    singlemulti "$BASE"
run amazon single_trained singlemulti "$AMZ_SQ"
run amazon concat concat "$BASE"
run mind   concat concat "$BASE"

# ---- P1: G4 (the decomposition baseline that goes in the paper) ---------------------------
run amazon g4_decompose decompose "$BASE" --max-tokens 768
run esci   g4_decompose decompose "$BASE" --max-tokens 768
run mind   g4_decompose decompose "$BASE" --max-tokens 768

# ---- P1: B5 ESCI trivial pipeline ---------------------------------------------------------
run esci b5_trivial esci_trivial "$BASE"

# ---- P2: B2 temperature multi-path (weakest control; 3 seeds on the cheap tasks) -----------
for s in 0 1 2; do
  run amazon "b2_t10_s$s" tempmulti "$AMZ_SQ" --temperature 1.0 --seed "$s"
  run esci   "b2_t10_s$s" tempmulti "$ESC_SQ" --temperature 1.0 --seed "$s"
done
run mind b2_t10_s0 tempmulti "$MND_SQ" --temperature 1.0 --seed 0

# ---- P3: MIND's remaining B2 seeds, last because they are the most expensive ---------------
run mind b2_t10_s1 tempmulti "$MND_SQ" --temperature 1.0 --seed 1
run mind b2_t10_s2 tempmulti "$MND_SQ" --temperature 1.0 --seed 2

note "=== dump-all done ==="
