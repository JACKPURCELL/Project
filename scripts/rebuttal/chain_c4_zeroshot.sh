#!/usr/bin/env bash
# C4 zero-shot chain. Same environment as run_offline.sh — the flashinfer sampler must stay off
# (its JIT kernel does not compile against this box's torch/gcc pair) and the tokenizer fork
# warning is noise at this fan-out.
set -uo pipefail
ROOT=/home/ubuntu/Project
cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
N=${N:-2048}

# Wait out any generation already holding the GPU; two vLLM engines on one card would both fit but
# would halve each other's throughput for no gain.
while pgrep -f "c4_zeroshot.py --stage gen --model 4b --arm perintent" >/dev/null; do sleep 30; done

echo "=== single-query arm ==="
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_zeroshot.py \
  --stage gen --model 4b --arm single --n-rows "$N" --gpu-mem 0.35

# The index is the hard dependency for every eval stage; it is written last by the builder, so its
# existence is the signal that the 1M pass finished rather than died halfway.
echo "=== waiting for the 1M index ==="
while [ ! -f "$ROOT/data/processed/c4_qwen3_embedding_4b/item_embeddings.npy" ]; do sleep 60; done

for arm in raw single perintent; do
  echo "=== eval: $arm ==="
  out="$ROOT/results/rebuttal/raw/c4__raw.jsonl"
  [ "$arm" != "raw" ] && out="$ROOT/results/rebuttal/raw/c4__4b_${arm}.jsonl"
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_zeroshot.py \
    --stage eval --model 4b --arm "$arm" --out "$out"
done

echo "=== analysis ==="
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/c4_analysis.py --model 4b
echo "=== chain done ==="
