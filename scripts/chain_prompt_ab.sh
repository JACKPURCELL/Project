#!/usr/bin/env bash
# Zero-shot prompt A/B on the v7 checkpoint: does a sentence in the prompt buy what plan B's
# training buys? Same checkpoint, same 512/intent draw, same greedy decoding -- the only thing that
# differs between arms is one added line in [RETRIEVAL DESCRIPTION REQUIREMENTS].
# The baseline is re-run rather than reused so all three come from one batch and pair exactly.
set -uo pipefail
ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="${ROOT}/data/processed/mind_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
LOG=$ROOT/logs/chain; OUT=$ROOT/reports/prompt_ab; S=$LOG/status_promptab.txt
mkdir -p "$LOG" "$OUT"; cd "$ROOT"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }
CK="$ROOT/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf"

note "=== prompt A/B start (pid $$) ==="
while :; do n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true); [[ "$n" -eq 0 ]] && break; sleep 120; done
for arm in "base:data/processed/mind_candidate_aware_intent_next1_v7" \
           "prose:data/processed/_promptab_prose" \
           "append:data/processed/_promptab_append"; do
  lbl=${arm%%:*}; dir=${arm##*:}
  note "EVAL $lbl"
  "$PY" scripts/eval_candidate_aware_testset.py --checkpoint "$CK" \
      --test-glob "$dir/test-*.parquet" --per-intent 512 --gpu-mem 0.35 \
      --label "$lbl" --out "$OUT/$lbl.md" --dump-rows "$OUT/$lbl.rows.jsonl" \
      >"$LOG/promptab_$lbl.log" 2>&1
  rc=$?; note "  rc=$rc -> $OUT/$lbl.md"
  [[ $rc -ne 0 ]] && note "  FAILED: $(tail -3 "$LOG/promptab_$lbl.log" | tr '\n' ' ' | cut -c1-200)"
done
note "=== prompt A/B done ==="
