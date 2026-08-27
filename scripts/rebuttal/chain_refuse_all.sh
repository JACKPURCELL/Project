#!/usr/bin/env bash
# Re-score every label-free arm with all six fusion strategies in one generation, so `advance` can
# be reported as the main rule without mixing columns from different runs. Generation and retrieval
# are shared across strategies, so asking for six costs what one costs.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=$ROOT/checkpoints
ALL=advance,rrf60,rrf10,zmax,interleave,budget_split
mkdir -p logs/refuse
say(){ echo "[refuse $(date '+%m-%d %H:%M:%S')] $*"; }

# prefix | index | label | checkpoint | temperature
JOBS=(
  "vg|vg|vgtrained_allfusion|$CK/vg_multi_intent_merged_step400|0.0"
  "cl|cl|cltrained_allfusion|$CK/cl_multi_intent_merged_step400|0.0"
  "sp|sp|sptrained_allfusion|$CK/sp_multi_intent_merged_step400|0.0"
  "st|st|sttrained_allfusion|$CK/st_multi_intent_merged_step400|0.0"
  "vg|vg|vgtrained_allfusion_t08|$CK/vg_multi_intent_merged_step400|0.8"
  "cl|cl|cltrained_allfusion_t08|$CK/cl_multi_intent_merged_step400|0.8"
  "sp|sp|sptrained_allfusion_t08|$CK/sp_multi_intent_merged_step400|0.8"
  "st|st|sttrained_allfusion_t08|$CK/st_multi_intent_merged_step400|0.8"
  "st_all|st|fulltest_steamtrained|$CK/st_multi_intent_merged_step400|0.0"
  "st_all|st|fulltest_steamtrained_t08|$CK/st_multi_intent_merged_step400|0.8"
  "st|st|steamtrained|$CK/st_multi_intent_merged_step400|0.0"
  "st|st|steamtrained_t08|$CK/st_multi_intent_merged_step400|0.8"
  "b14|b14|b14trained_allfusion|$CK/b14_multi_intent_merged_step350|0.0"
  "b14|b14|b14trained_allfusion_t08|$CK/b14_multi_intent_merged_step350|0.8"
  "b14_all|b14|b14trained_allfusion|$CK/b14_multi_intent_merged_step350|0.0"
  "b14_all|b14|b14trained_allfusion_t08|$CK/b14_multi_intent_merged_step350|0.8"
  "s14|s14|trained_allfusion|$CK/s14_multi_intent_merged_step350|0.0"
  "s14|s14|trained_allfusion_t08|$CK/s14_multi_intent_merged_step350|0.8"
  "s14_all|s14|trained_allfusion|$CK/s14_multi_intent_merged_step350|0.0"
  "s14_all|s14|trained_allfusion_t08|$CK/s14_multi_intent_merged_step350|0.8"
  "t14|t14|trained_allfusion|$CK/t14_multi_intent_merged_step350|0.0"
  "t14|t14|t14trained_allfusion_t08|$CK/t14_multi_intent_merged_step350|0.8"
  "t14_all|t14|trained_allfusion|$CK/t14_multi_intent_merged_step350|0.0"
  "t14_all|t14|t14trained_allfusion_t08|$CK/t14_multi_intent_merged_step350|0.8"
)
i=0
for spec in "${JOBS[@]}"; do
  IFS='|' read -r pfx idx label ckpt temp <<< "$spec"
  gpu=$(( i % 8 ))
  extra=(); [ "$temp" != "0.0" ] && extra=(--temperature "$temp" --gen-seed 1)
  say "launch $pfx/$label (T=$temp) GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/category_fusion_eval.py \
    --prefix "$pfx" --index-prefix "$idx" --checkpoint "$ckpt" --label "$label" \
    --n-rows 2048 --seed 0 --fusion "$ALL" --gpu-mem 0.28 "${extra[@]}" \
    > "logs/refuse/${pfx}__${label}.log" 2>&1 &
  i=$(( i + 1 ))
  if [ $(( i % 8 )) -eq 0 ]; then wait; say "wave done ($i/${#JOBS[@]})"; fi
done
wait
say "ALL DONE"
