#!/usr/bin/env bash
# Re-run the generalisation evals so every arm reports NDCG@{10,100} and Recall@{10,100}, and add
# the two things the main-text tables are missing: the label-free fusion protocol on VG/Clothing/
# Sports (it existed only for Steam), and the no-generation floor everywhere.
#
# No training. Every dataset already has its index, its data and its merged checkpoint.
#
# The re-run is unavoidable: the old rows parquet stored NDCG@10 only, and a zero there is any rank
# past 10, so @100 cannot be recovered without regenerating. This version stores the rank and the
# query text, which makes any future metric free.
#
# Arms are the five the main-text table actually uses. Work is sharded one GPU per job.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
BEAUTY="$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf"
BASE="Qwen/Qwen3-4B-Instruct-2507"
mkdir -p logs/metrics_refresh
say(){ echo "[refresh $(date '+%m-%d %H:%M:%S')] $*"; }

JOBS=()
for p in vg cl sp st; do
  CK="$ROOT/checkpoints/${p}_multi_intent_merged_step400"
  JOBS+=("transfer|$p|base_perintent|perintent|$BASE")
  JOBS+=("transfer|$p|base_single|single|$BASE")
  JOBS+=("transfer|$p|beautytrained_perintent|perintent|$BEAUTY")
  JOBS+=("transfer|$p|${p}trained_perintent|perintent|$CK")
  JOBS+=("transfer|$p|${p}trained_single|single|$CK")
done
for p in vg cl sp; do        # Steam's fusion arms already exist; its ranks are stored so its
  CK="$ROOT/checkpoints/${p}_multi_intent_merged_step400"   # metrics come free from the parquet
  JOBS+=("fusion|$p|base|-|$BASE")
  JOBS+=("fusion|$p|${p}trained|-|$CK")
done
say "${#JOBS[@]} jobs over 8 GPUs"

run_job(){
  local gpu="$1" spec="$2"
  IFS='|' read -r kind pfx label arm ckpt <<< "$spec"
  local log="logs/metrics_refresh/${kind}_${pfx}_${label}.log"
  if [ "$kind" = transfer ]; then
    CUDA_VISIBLE_DEVICES="$gpu" $PY scripts/rebuttal/category_transfer_eval.py \
      --prefix "$pfx" --arm "$arm" --checkpoint "$ckpt" --label "$label" \
      --n-per-intent 512 --gpu-mem 0.30 > "$log" 2>&1
  else
    CUDA_VISIBLE_DEVICES="$gpu" $PY scripts/rebuttal/category_fusion_eval.py \
      --prefix "$pfx" --checkpoint "$ckpt" --label "$label" \
      --n-rows 2048 --gpu-mem 0.30 > "$log" 2>&1
  fi
  local rc=$?
  [ $rc -eq 0 ] && say "OK   ${kind} ${pfx} ${label}" || say "FAIL ${kind} ${pfx} ${label} (rc=$rc, see $log)"
}

i=0
for spec in "${JOBS[@]}"; do
  gpu=$(( i % 8 ))
  run_job "$gpu" "$spec" &
  i=$(( i + 1 ))
  # one job per GPU in flight; wait for the wave to drain before starting the next
  if [ $(( i % 8 )) -eq 0 ]; then wait; say "wave done ($i/${#JOBS[@]})"; fi
done
wait
say "ALL DONE"
