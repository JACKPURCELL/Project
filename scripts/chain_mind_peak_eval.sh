#!/usr/bin/env bash
# Evaluate each MIND arm at its validation-PEAK checkpoint under the real protocol, to answer one
# question: does checkpoint selection change the conclusions drawn from step 400?
#
# Peak steps come from the in-training validation macro (128 rows, 32/intent). That signal is known
# to be unreliable -- it reversed the sign of two intent-level results earlier, and v13 sits 2nd on
# it while sitting 4th under the 2048-row protocol. So this is NOT "the better protocol", it is a
# test of how much the choice matters. Note also that peak-picking rewards a noisy curve: it lifted
# v8 by +0.025 and v11 by +0.021 but v7 by only +0.006, tracking each arm's plateau sd (0.0106 /
# 0.0049 / 0.0072) rather than its quality.
set -uo pipefail
ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="${ROOT}/data/processed/mind_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
LOG=$ROOT/logs/chain; OUT=$ROOT/reports/protocol_eval_peak; S=$LOG/status_peak.txt
mkdir -p "$LOG" "$OUT"; cd "$ROOT"
GLOB="data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

note "=== MIND peak-checkpoint eval start (pid $$) ==="
while :; do n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true); [[ "$n" -eq 0 ]] && break; sleep 120; done

# arm : experiment : val-peak step
for a in "v7:mind_candidate_aware_intent_next1_v7_subcat_400step:320" \
         "v8:mind_v8_aru_400step:260" \
         "v11:mind_v11_nostdnorm_400step:240" \
         ; do
  lbl=${a%%:*}; rest=${a#*:}; exp=${rest%%:*}; step=${rest##*:}
  CK="$ROOT/checkpoints/$exp/global_step_$step/actor"
  [[ -d "$CK" ]] || { note "SKIP $lbl: no $CK"; continue; }
  if ! ls "$CK"/merged_hf/*.safetensors >/dev/null 2>&1; then
    note "MERGE $lbl @ $step"
    CUDA_VISIBLE_DEVICES="" "$PY" -m verl.model_merger merge --backend fsdp \
      --local_dir "$CK" --target_dir "$CK/merged_hf" >"$LOG/merge_peak_$lbl.log" 2>&1
    ls "$CK"/merged_hf/*.safetensors >/dev/null 2>&1 || { note "  MERGE FAILED"; continue; }
  fi
  note "EVAL $lbl @ step $step"
  "$PY" scripts/eval_candidate_aware_testset.py --checkpoint "$CK/merged_hf" \
      --test-glob "$GLOB" --per-intent 512 --gpu-mem 0.35 --label "${lbl}_peak${step}" \
      --out "$OUT/$lbl.md" --dump-rows "$OUT/$lbl.rows.jsonl" >"$LOG/eval_peak_$lbl.log" 2>&1
  rc=$?; note "  rc=$rc -> $OUT/$lbl.md"
  [[ $rc -ne 0 ]] && note "  FAILED: $(tail -3 "$LOG/eval_peak_$lbl.log" | tr '\n' ' ' | cut -c1-200)"
done
# v10's peak IS step 400, already evaluated in reports/protocol_eval/v10.*
note "v10 peak == step 400, reusing reports/protocol_eval/v10.rows.jsonl"
note "=== done ==="
