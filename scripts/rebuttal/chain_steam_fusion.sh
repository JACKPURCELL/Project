#!/usr/bin/env bash
# Steam under A1's label-free protocol, so the number can be put next to published sequential
# recommenders instead of only next to our own arms.
#
# Published Steam, full unsampled ranking (Petrov & Macdonald 2023, "Turning Dross Into Gold Loss"):
#   BPR-MF 0.0223 | SASRec 0.0506 | GRU4Rec 0.0610 | SASRec+ 0.0641 | BERT4Rec 0.0662  (NDCG@10)
#
# This run removes oracle routing — the biggest remaining gap to that protocol. Two differences
# stay and must be stated wherever the numbers appear: their Steam is 281,428 users / 13,044 items
# after their own preprocessing against our 459,249 / 15,130, and our test rows are still only
# purchases where at least one intent rule fired.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
ST=$(ls -d "$ROOT"/checkpoints/st_multi_intent_merged_step* 2>/dev/null | tail -1)
say(){ echo "[st-fuse $(date +%H:%M:%S)] $*"; }

say "waiting for the GPU..."
while pgrep -f "run_joint_multi_intent_grpo" >/dev/null \
   || pgrep -f "category_transfer_eval" >/dev/null \
   || pgrep -f "g2_cross_retriever" >/dev/null; do sleep 120; done

run(){ say "$1"; CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_fusion_eval.py \
  --prefix st --checkpoint "$2" --label "$1" --n-rows 2048 --gpu-mem 0.35 || say "$1 FAILED"; }
run base "Qwen/Qwen3-4B-Instruct-2507"
[ -n "${ST:-}" ] && run steamtrained "$ST" || say "no Steam checkpoint; skipped trained arm"
say "DONE — results/rebuttal/fusion_st__*.json"
