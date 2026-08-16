#!/usr/bin/env bash
# Merge + evaluate the D1 checkpoint on the real 2,048-row protocol, then hand off to E1.
#
# The D1 training curves live on the 128-row in-training validation set (32 rows/intent), which
# HANDOFF §6 is explicit about: it disagrees with the real protocol even in level and has reversed
# the sign of intent-level results before. Differences like "mean target rank 7,576 vs 8,440" are
# not conclusions until they are re-measured on the 2,048-row protocol.
set -uo pipefail
ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
LOG=$ROOT/logs/rebuttal; S=$LOG/status_d1_eval.txt
mkdir -p "$LOG"; cd "$ROOT"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

EXP=amazon_d1_purendcg_400step
CK=$ROOT/checkpoints/$EXP/global_step_400/actor

note "=== D1 eval start (pid $$) ==="
while :; do n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true); [[ "$n" -eq 0 ]] && break; sleep 60; done

if ! ls "$CK"/merged_hf/*.safetensors >/dev/null 2>&1; then
  note "MERGE $EXP step 400"
  CUDA_VISIBLE_DEVICES="" "$PY" -m verl.model_merger merge --backend fsdp \
      --local_dir "$CK" --target_dir "$CK/merged_hf" >"$LOG/merge_d1.log" 2>&1
  ls "$CK"/merged_hf/*.safetensors >/dev/null 2>&1 || { note "  MERGE FAILED"; exit 1; }
fi
note "  merged"

if [[ ! -s "$ROOT/results/rebuttal/raw/amazon__d1_purendcg.jsonl" ]]; then
  note "DUMP amazon/d1_purendcg"
  "$PY" scripts/rebuttal/dump_artifacts.py --task amazon --arm d1_purendcg --mode perintent \
      --checkpoint "$CK/merged_hf" --out "$ROOT/results/rebuttal/raw/amazon__d1_purendcg" \
      --gpu-mem 0.35 >"$LOG/dump_amazon_d1.log" 2>&1
  note "  rc=$? | $(grep -E 'MACRO|parse rate' "$LOG/dump_amazon_d1.log" | tr '\n' ' ' | cut -c1-160)"
fi

note "handing off to E1"
bash scripts/rebuttal/chain_train_e1.sh
note "=== D1 eval + E1 done ==="
