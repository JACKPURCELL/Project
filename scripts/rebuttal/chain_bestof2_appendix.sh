#!/usr/bin/env bash
# The second generation passes the appendix tables still need, so every \sys cell can report the
# same best-of-2 quantity the main tables do. Same sampling as run_amazon_t08_now.sh throughout:
# temperature 0.8, top-p 0.95, sampling seed 1, greedy pass untouched.
#
#   esci/intentq_t08              -> app:b3's product-search block
#   amazon/d1_purendcg_t08        -> app:reward's pure-NDCG arm (its \sys arm already has a pass)
#   transfer {vg,cl,sp} beautytrained_perintent_t08 -> app:transfer's no-retraining row
#
# GPU 7 holds the gemma dump; everything else is free apart from the shared embedding server.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=$ROOT/checkpoints
BEAUTY=$CK/amazon_multi_intent_400step/global_step_400/actor/merged_hf
mkdir -p logs/bestof2_appendix
say(){ echo "[b2app $(date '+%m-%d %H:%M:%S')] $*"; }

CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/dump_artifacts.py --task esci --arm intentq_t08 \
  --mode perintent --checkpoint "$CK/esci_multi_intent_400step/global_step_400/actor/merged_hf" \
  --out results/rebuttal/raw/esci__intentq_t08 --temperature 0.8 --seed 1 --gpu-mem 0.30 \
  > logs/bestof2_appendix/esci_t08.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 $PY scripts/rebuttal/dump_artifacts.py --task amazon --arm d1_purendcg_t08 \
  --mode perintent --checkpoint "$CK/amazon_d1_purendcg_400step/global_step_400/actor/merged_hf" \
  --out results/rebuttal/raw/amazon__d1_purendcg_t08 --temperature 0.8 --seed 1 --gpu-mem 0.30 \
  > logs/bestof2_appendix/d1_t08.log 2>&1 &

gpu=2
for p in vg cl sp; do
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix "$p" --arm perintent --checkpoint "$BEAUTY" \
    --label "beautytrained_perintent_t08" \
    --n-per-intent 512 --seed 0 --temperature 0.8 --gen-seed 1 --gpu-mem 0.30 \
    > "logs/bestof2_appendix/${p}_beauty_t08.log" 2>&1 &
  gpu=$(( gpu + 1 ))
done
say "5 jobs launched"
wait
say "ALL DONE"
