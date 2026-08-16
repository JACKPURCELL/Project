#!/usr/bin/env bash
# Sonnet eval + report. Runs last: it needs the finished 1M index, the embedding server free of the
# index build, and the 4B chains done (they own the shared raw-floor dump and write its ranks).
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python

# The 4B v1 npz is the last artefact the earlier chains produce; its presence plus no live
# c4_zeroshot process means the GPU and the raw dump are both free.
while [ ! -f "$ROOT/results/rebuttal/raw/c4__4b_v1.npz" ] \
   || pgrep -f "c4_zeroshot.py --stage" >/dev/null \
   || pgrep -f "chain_c4_sonnet.sh" >/dev/null; do
  sleep 30
done

for arm in perintent v1 single; do
  echo "=== sonnet eval: $arm ==="
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_zeroshot.py --stage eval --model sonnet \
    --arm "$arm" --out "$ROOT/results/rebuttal/raw/c4__sonnet_${arm}.jsonl"
done

echo "=== sonnet analysis ==="
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_analysis.py --model sonnet \
  --out "$ROOT/results/rebuttal/C4_zeroshot_sonnet.md"
echo "=== sonnet chain done ==="
