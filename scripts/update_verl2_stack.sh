#!/usr/bin/env bash
# Update the verl2 Python stack and rebuild flash-attn for A100/sm80 only.
set -euo pipefail

PY=${PY:-/home/ubuntu/miniconda3/envs/verl2/bin/python}

if [[ -z "${CUDA_HOME:-}" ]]; then
  NVCC_PATH=$(command -v nvcc || true)
  if [[ -n "$NVCC_PATH" ]]; then
    export CUDA_HOME
    CUDA_HOME=$(cd "$(dirname "$NVCC_PATH")/.." && pwd)
  else
    export CUDA_HOME=/usr/local/cuda
  fi
fi
export TORCH_CUDA_ARCH_LIST="8.0"
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export MAX_JOBS=${MAX_JOBS:-16}
export NVCC_THREADS=${NVCC_THREADS:-4}

echo "python=$PY"
"$PY" --version
"$PY" -m pip --version

echo "=== before ==="
"$PY" -m pip show torch transformers vllm flash-attn || true

echo "=== update build tooling ==="
"$PY" -m pip install -U pip setuptools wheel packaging ninja

echo "=== update transformers and vllm ==="
"$PY" -m pip install -U transformers vllm

echo "=== rebuild flash-attn from source for TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST ==="
"$PY" -m pip uninstall -y flash-attn || true
"$PY" -m pip install --no-build-isolation --no-cache-dir --no-binary flash-attn flash-attn

echo "=== after ==="
"$PY" -m pip show torch transformers vllm flash-attn

echo "=== import check ==="
"$PY" - <<'PY'
import torch
import transformers
import vllm
import flash_attn

print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
print("flash_attn", flash_attn.__version__)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu0", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY

echo "done"
