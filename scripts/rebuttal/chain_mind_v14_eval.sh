#!/usr/bin/env bash
# Wait for the v14 single arm to finish training, then evaluate all eight arms on the test set.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="${ROOT}/data/processed/mind_qwen3_embedding_4b"
say(){ echo "[eval $(date '+%m-%d %H:%M:%S')] $*"; }

say "waiting for training to finish"
while pgrep -f "verl.trainer.main_ppo" >/dev/null; do sleep 120; done
sleep 60   # let the merge in chain_mind_v14.sh land
while pgrep -f "verl.model_merger" >/dev/null; do sleep 60; done

M="checkpoints/mind_v14_nocand_singlemulti_400step/global_step_400/actor/merged_hf"
[ -d "$M" ] || { say "FATAL: $M missing — single arm did not finish or merge"; exit 1; }
say "evaluating"
CUDA_VISIBLE_DEVICES=0 /home/ubuntu/miniconda3/envs/verl_old/bin/python \
  scripts/rebuttal/mind_v14_testset_eval.py --gpu-mem 0.60 \
  > logs/mind_v14/testset_eval.log 2>&1
say "done -> results/rebuttal/MIND_V14_TESTSET.md"
