#!/usr/bin/env bash
# best-of-2 on the four replication datasets, queued behind the s14 chain and behind the GLoSS Sports
# transfer that is already waiting on it. One second pass per dataset at temperature 0.8, same rows,
# same checkpoint, same fixed score-norm fusion as the tables.
set -u
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH=/home/ubuntu/Project/src:/home/ubuntu/Project/scripts/rebuttal
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
say() { echo "[bo2 $(date +%H:%M:%S)] $*"; }

say "waiting for the s14 chain, the MIND pass and the GLoSS Sports transfer"
while pgrep -f "[m]ain_ppo" >/dev/null \
   || pgrep -f "[c]ategory_fusion_eval" >/dev/null \
   || pgrep -f "[c]ategory_transfer_eval" >/dev/null \
   || pgrep -f "[d]ump_artifacts.py" >/dev/null \
   || pgrep -f "[g]loss_ckpt_on_2023" >/dev/null; do sleep 60; done
sleep 60
say "GPUs free"

for P in vg cl sp st; do
  CK=/home/ubuntu/Project/checkpoints/${P}_multi_intent_merged_step400
  say "$P second pass (t=0.8, gen-seed 1)"
  $PY scripts/rebuttal/category_fusion_eval.py --prefix "$P" --checkpoint "$CK" \
    --label "${P}trained_allfusion_t08" --n-rows 2048 --seed 0 --gen-seed 1 --temperature 0.8 \
    --fusion rrf60,rrf10,zmax,interleave,budget_split --gpu-mem 0.35 > "logs/b14/bo2_${P}.log" 2>&1
  say "$P rc=$?"
  $PY scripts/rebuttal/bestof2_from_rows.py --name "$P" \
    --pass1 "results/rebuttal/fusion_${P}__${P}trained_allfusion_rows.parquet" \
    --pass2 "results/rebuttal/fusion_${P}__${P}trained_allfusion_t08_rows.parquet" \
    --fusion zmax | tee "results/rebuttal/bestof2_${P}.txt"
done
say "=== FOUR-DATASET BESTOF2 DONE ==="
