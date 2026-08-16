#!/usr/bin/env bash
# Amazon-C4 through BLAIR-large on Rec-R1's own test set.
#
# Rec-R1 Table 2 reports NDCG@100 on four held-out domains with the ORIGINAL unmodified query as
# the BLAIR-large baseline:
#
#     Video Games 24.86 | Baby 22.44 | Office 18.92 | Sports 24.54
#     Rec-R1-3B   26.51 | 27.04      | 23.10        | 27.40
#
# Our `raw` arm is definitionally the same thing, so it is the pipeline check: if raw does not land
# near those four numbers, the index, the pooling or the document format is wrong and nothing
# downstream means anything. Everything else is only worth reading after that gate passes.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
export BLAIR_MODEL=${BLAIR_MODEL:-hyp1231/blair-roberta-large}
IDX=${IDX:-$ROOT/data/processed/c4_blair_roberta_large}
QIDS="$ROOT/data/processed/c4_test_qids_crossdomain.json"
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
N=1722
say() { echo "[blair $(date +%H:%M:%S)] $*"; }

say "waiting for the BLAIR index..."
while [ ! -f "$IDX/item_embeddings.npy" ]; do
  pgrep -f c4_build_blair_index >/dev/null || { say "FATAL: builder gone, no index"; exit 1; }
  sleep 30
done
say "index ready"

run() {  # name arm
  local name=$1 arm=$2
  local out="$ROOT/results/rebuttal/raw/c4blair__${name}.jsonl"
  if [ ! -f "$out" ]; then
    say "gen $name"
    CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_zeroshot.py --stage gen --model 4b \
      --arm "$arm" --n-rows $N --qids "$QIDS" --gpu-mem 0.35 --out "$out" \
      || { say "$name gen FAILED"; return 1; }
  fi
  say "eval $name"
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_zeroshot.py --stage eval --model 4b \
    --arm "$arm" --retriever blair --index "$IDX" --out "$out" || say "$name eval FAILED"
}

run raw        raw          # the gate: must reproduce Rec-R1's BLAIR-large baseline
run rev_single rev_single   # Rec-R1's own method, reproduced: one review-style rewrite
run v4         v4           # ours: four review-style lanes, fused
run single     single       # listing register, one query
run v1         v1           # listing register, three lanes, fused

say "report"
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_blair_report.py
say "done"
