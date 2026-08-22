#!/usr/bin/env bash
# The five-strategy fusion grid on the four replication datasets, under A1's label-free protocol.
#
# Why: the appendix reports all five strategies on Beauty and MIND, but the four replication
# datasets were only ever run with rrf60, which is the sole reason the main text quotes rrf60
# throughout. That is a coverage gap, not a result: on the two main tasks score-norm (zmax) is the
# best or near-best strategy and turns MIND's tie under rrf60 (-0.0033) into +0.0343. Filling the
# grid is what makes "one fixed strategy for all six datasets" a choice we can defend with the whole
# table on the page rather than one dictated by which run happened to exist.
#
# Generation and retrieval are shared across strategies, so five cost the same as one.
#
# Labels are suffixed `_allfusion` so the published `fusion_{vg,cl,sp,st}__*trained.json` files are
# not overwritten. Their rrf60 numbers must reproduce the old ones to about +/-0.001 (greedy
# decoding under a batching server, see app:a3); a larger gap means something other than the fusion
# rule moved and the grid should not be trusted until that is explained.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
FUSIONS=rrf60,rrf10,zmax,interleave,budget_split
LOGD="$ROOT/logs/fusion_grid"; mkdir -p "$LOGD"
say(){ echo "[grid $(date +%H:%M:%S)] $*"; }

run(){   # prefix gpu checkpoint-glob
  local pfx=$1 gpu=$2 glob=$3
  local ckpt; ckpt=$(ls -d $glob 2>/dev/null | tail -1)
  if [ -z "$ckpt" ]; then say "no checkpoint for $pfx ($glob) — skipped"; return; fi
  say "$pfx on GPU $gpu <- $ckpt"
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/category_fusion_eval.py \
    --prefix "$pfx" --checkpoint "$ckpt" --label "${pfx}trained_allfusion" \
    --n-rows 2048 --seed 0 --gpu-mem 0.35 --fusion "$FUSIONS" \
    > "$LOGD/${pfx}.log" 2>&1
  local rc=$?
  [ $rc -eq 0 ] && say "OK   $pfx" || say "FAIL $pfx (rc=$rc, see $LOGD/${pfx}.log)"
}

run vg 0 "$ROOT/checkpoints/vg_multi_intent_merged_step*" &
run cl 1 "$ROOT/checkpoints/cl_multi_intent_merged_step*" &
run sp 2 "$ROOT/checkpoints/sp_multi_intent_merged_step*" &
run st 3 "$ROOT/checkpoints/st_multi_intent_merged_step*" &
wait
say "DONE — results/rebuttal/fusion_{vg,cl,sp,st}__*trained_allfusion.json"
