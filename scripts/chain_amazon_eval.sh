#!/usr/bin/env bash
# Amazon: ARU vs baseline, both at step 400.
#
# Matched last-step on purpose. The ARU run was launched with SAVE_FREQ=1000, so only its final
# checkpoint exists, while the baseline has 20. Its own validation curve says step 400 is NOT its
# best point (recall@100 peaks 0.1953 at step 330 against 0.1719 at 400; mean rank bottoms at 7,283
# on step 240 against 8,123), so letting the baseline pick a val-peak here would compare one arm's
# best against the other's last. Both at 400 is the only fair read available from what exists.
set -uo pipefail
ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export AMAZON_EMBEDDING_URL="http://127.0.0.1:8001"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
LOG=$ROOT/logs/chain; OUT=$ROOT/reports/amazon_aru; S=$LOG/status_amazon_eval.txt
mkdir -p "$LOG" "$OUT"; cd "$ROOT"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

note "=== amazon eval start (pid $$) ==="
while :; do n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true); [[ "$n" -eq 0 ]] && break; sleep 120; done

for arm in "aru:amazon_aru_smoke_2step" "base:amazon_multi_intent_400step"; do
  lbl=${arm%%:*}; exp=${arm##*:}
  CK="$ROOT/checkpoints/$exp/global_step_400/actor"
  if ! ls "$CK"/merged_hf/*.safetensors >/dev/null 2>&1; then
    note "MERGE $lbl"
    CUDA_VISIBLE_DEVICES="" "$PY" -m verl.model_merger merge --backend fsdp \
      --local_dir "$CK" --target_dir "$CK/merged_hf" >"$LOG/merge_amazon_$lbl.log" 2>&1
    ls "$CK"/merged_hf/*.safetensors >/dev/null 2>&1 || { note "  MERGE FAILED"; continue; }
  fi
  note "EVAL $lbl"
  "$PY" scripts/eval_amazon_multi_intent_testset.py --checkpoint "$CK/merged_hf" \
      --per-intent 512 --gpu-mem 0.40 --label "$lbl" \
      --out "$OUT/$lbl.md" --dump-rows "$OUT/$lbl.rows.jsonl" \
      >"$LOG/eval_amazon_$lbl.log" 2>&1
  rc=$?; note "  rc=$rc -> $OUT/$lbl.md"
  [[ $rc -ne 0 ]] && note "  FAILED: $(tail -3 "$LOG/eval_amazon_$lbl.log" | tr '\n' ' ' | cut -c1-200)"
done
note "=== amazon eval done ==="
