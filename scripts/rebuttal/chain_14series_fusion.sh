#!/usr/bin/env bash
# The label-free fused arm on the three 2014 Amazon replications, which is the protocol that is
# comparable to published sequential recommenders: one fused list per purchase, full catalogue,
# scored against the actual next purchase, no intent label read anywhere.
#
# Two test sets per dataset: `<p>_all` is every test purchase (the denominator an external
# comparison needs) and `<p>` is the intent-rule-firing subset. Two passes each, greedy and
# temperature 0.8 / seed 1, so the table can show both a single pass and best-of-2.
# t14 has neither pass yet; b14 and s14 already have their greedy ones.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=$ROOT/checkpoints
mkdir -p logs/fusion_14
say(){ echo "[f14 $(date '+%m-%d %H:%M:%S')] $*"; }

# prefix | index | label | checkpoint | temperature
JOBS=(
  "b14|b14|b14trained_allfusion_t08|$CK/b14_multi_intent_merged_step350|0.8"
  "b14_all|b14|b14trained_allfusion_t08|$CK/b14_multi_intent_merged_step350|0.8"
  "s14|s14|trained_allfusion_t08|$CK/s14_multi_intent_merged_step350|0.8"
  "s14_all|s14|trained_allfusion_t08|$CK/s14_multi_intent_merged_step350|0.8"
  "t14|t14|t14trained_allfusion|$CK/t14_multi_intent_merged_step350|0.0"
  "t14_all|t14|t14trained_allfusion|$CK/t14_multi_intent_merged_step350|0.0"
  "t14|t14|t14trained_allfusion_t08|$CK/t14_multi_intent_merged_step350|0.8"
)
gpu=0
for spec in "${JOBS[@]}"; do
  IFS='|' read -r pfx idx label ckpt temp <<< "$spec"
  say "launch $pfx/$label (T=$temp) on GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/category_fusion_eval.py \
    --prefix "$pfx" --index-prefix "$idx" --checkpoint "$ckpt" --label "$label" \
    --n-rows 2048 --seed 0 --temperature "$temp" --gen-seed 1 --gpu-mem 0.28 \
    > "logs/fusion_14/${pfx}__${label}.log" 2>&1 &
  gpu=$(( gpu + 1 ))
done
wait
say "wave 1 done; t14_all t08"
CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/category_fusion_eval.py \
  --prefix t14_all --index-prefix t14 --checkpoint "$CK/t14_multi_intent_merged_step350" \
  --label t14trained_allfusion_t08 --n-rows 2048 --seed 0 --temperature 0.8 --gen-seed 1 \
  --gpu-mem 0.30 > logs/fusion_14/t14_all__t14trained_allfusion_t08.log 2>&1
say "ALL DONE"
