#!/usr/bin/env bash
# Evaluate the full-training-set policy at step 400, the matched-compute point.
#
# Why: the step-950 run changes two things at once against the published number — 15,573 rows
# instead of a balanced 12,593, and 950 steps instead of 400. This checkpoint holds the data change
# at the published step count, so the two can be separated. It was merged out of the run before
# rotation deleted it (max_actor_ckpt_to_keep=4).
#
# Labels end in `full400` so nothing existing is touched.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
PFX=b14
MERGED="$ROOT/checkpoints/b14_full_merged_step400"
FUSIONS=advance,zmax,rrf60,rrf10,interleave,budget_split
LOGD="$ROOT/logs/b14_full"; mkdir -p "$LOGD"
say(){ echo "[b14-400-eval $(date '+%m-%d %H:%M:%S')] $*"; }

[ -d "$MERGED" ] || { say "missing $MERGED"; exit 1; }
say "waiting for the step-950 evaluation to clear"
while pgrep -f "category_fusion_eval|category_transfer_eval" >/dev/null; do sleep 30; done

ti(){ say "$1"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix $PFX --arm "$2" --checkpoint "$MERGED" --label "$1" --n-per-intent 512 --gpu-mem 0.30 \
  ${4:-} > "$LOGD/$1.log" 2>&1 || say "$1 FAILED"; }
fu(){ say "fusion $2 ($1)"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_fusion_eval.py \
  --prefix "$1" --index-prefix $PFX --checkpoint "$MERGED" --label "$2" --n-rows 2048 --seed 0 \
  --gpu-mem 0.30 --fusion "$FUSIONS" ${4:-} > "$LOGD/$1_$2.log" 2>&1 || say "$2 FAILED"; }

say "greedy pass"
ti b14_b14full400_perintent perintent 0 &
ti b14_b14full400_single    single    1 &
fu b14     b14full400_allfusion 2 &
fu b14_all b14full400_allfusion 3 &
wait

say "temperature-0.8 pass"
ti b14_b14full400_perintent_t08 perintent 0 "--temperature 0.8 --gen-seed 1" &
fu b14     b14full400_allfusion_t08 2 "--temperature 0.8 --gen-seed 1" &
fu b14_all b14full400_allfusion_t08 3 "--temperature 0.8 --gen-seed 1" &
wait
say "ALL DONE"
