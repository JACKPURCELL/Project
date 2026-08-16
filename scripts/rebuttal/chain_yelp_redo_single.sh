#!/usr/bin/env bash
# Re-run Yelp's single-query arms after rebuilding their rows with the same four intents.
#
# The first pass used the generic single-query prep, whose `active_intents` only knows Amazon's
# rules — so `locality` never appeared on a single-query row and the single arm's macro averaged
# three intents while the per-intent arm's averaged four. The direction happened to be against us
# (locality is the weakest lane, and only the per-intent side carried it), but two macros over
# different intent sets are not the same quantity and cannot sit in one table.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
BEAUTY="$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf"
YL=$(ls -d "$ROOT"/checkpoints/yl_multi_intent_merged_step* 2>/dev/null | tail -1)
say(){ echo "[yl-redo $(date +%H:%M:%S)] $*"; }

say "waiting for the rebuild and the GPU..."
while pgrep -f prepare_yelp_single_query >/dev/null \
   || pgrep -f category_fusion_eval >/dev/null \
   || pgrep -f verl.trainer >/dev/null; do sleep 60; done
[ -d data/processed/yl_single_query ] || { say "FATAL: rebuild produced nothing"; exit 1; }

run(){ say "$1"; CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix yl --arm "$2" --checkpoint "$3" --label "$1" --n-per-intent 512 || say "$1 FAILED"; }
# Only the single arms changed; the per-intent arms already used the four Yelp intents. Re-running
# them anyway would only add sampling noise to numbers that are already correct.
run base_single          single "Qwen/Qwen3-4B-Instruct-2507"
run beautytrained_single single "$BEAUTY"
[ -n "${YL:-}" ] && run cattrained_single single "$YL" || say "no Yelp checkpoint"
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_report.py --prefix yl || true
say "DONE"
