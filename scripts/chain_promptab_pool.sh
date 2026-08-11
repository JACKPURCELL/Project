#!/usr/bin/env bash
# Fourth prompt arm: reuse candidate wording from the impression pool. Queued after the running
# base/prose/append A/B so all four come off the same checkpoint and the same 512/intent draw.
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

note "=== pool arm armed (pid $$), waiting for the base/prose/append run ==="
while ! grep -q "prompt A/B done" "$S" 2>/dev/null; do sleep 60; done
while :; do n=$(ps -eo cmd --no-headers | grep -c "[e]val_candidate_aware\|[m]ain_ppo" || true); [[ "$n" -eq 0 ]] && break; sleep 60; done
note "EVAL pool"
"$PY" scripts/eval_candidate_aware_testset.py --checkpoint "$CK" \
    --test-glob "data/processed/_promptab_pool/test-*.parquet" --per-intent 512 --gpu-mem 0.35 \
    --label pool --out "$OUT/pool.md" --dump-rows "$OUT/pool.rows.jsonl" \
    >"$LOG/promptab_pool.log" 2>&1
rc=$?; note "  rc=$rc -> $OUT/pool.md"
[[ $rc -ne 0 ]] && note "  FAILED: $(tail -3 "$LOG/promptab_pool.log" | tr '\n' ' ' | cut -c1-200)"
note "=== pool arm done ==="
