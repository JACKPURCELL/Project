#!/usr/bin/env bash
# Second half of the C4 zero-shot comparison: evaluate the v1 lane set and rebuild the report so
# all three candidate sets appear in one table. Runs after chain_c4_zeroshot.sh, which owns the
# index wait and the v3/single/raw evals.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python

# The v1 generation and the whole first chain must both be done: the analysis reads every dump.
while pgrep -f "c4_zeroshot.py --stage" >/dev/null || pgrep -f chain_c4_zeroshot.sh >/dev/null; do
  sleep 30
done

echo "=== eval: v1 ==="
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_zeroshot.py --stage eval --model 4b --arm v1 \
  --out "$ROOT/results/rebuttal/raw/c4__4b_v1.jsonl"

echo "=== analysis (all three sets) ==="
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_analysis.py --model 4b
echo "=== v1 chain done ==="
