# Gemma 4 vLLM Environment

## Environment

`verl_fsdp_gemma` was cloned from `verl_fsdp`. The source environment was not modified.

| Package | Version |
|---|---:|
| Python | 3.12.13 |
| PyTorch | 2.10.0+cu128 |
| Triton | 3.6.0 |
| vLLM | 0.19.1 |
| Transformers | 5.5.3 |
| FlashAttention | 2.8.3.post1 |
| FlashInfer | 0.6.6 |
| compressed-tensors | 0.15.0.1 |

Removed `sgl-kernel 0.3.9.post2` because it installed a conflicting
`triton_kernels` module that called the unavailable
`triton.language.constexpr_function` API. Removed the unused legacy
`outlines 0.1.11` package because it conflicted with vLLM's
`outlines_core 0.2.11` requirement.

## Validation

- `Gemma4ForConditionalGeneration` is registered by vLLM.
- `google/gemma-4-E4B-it` loaded on one A100 with `TRITON_ATTN`.
- Model weights used 15.16 GiB.
- A 4,096-token KV cache initialized successfully.
- The OpenAI-compatible server started without `std::bad_alloc`.
- A chat completion with `enable_thinking=false` succeeded and returned
  `reasoning: null`.
- `verl`, FlashAttention, and FlashInfer import successfully.

`pip check` only reports the pre-existing `decord 0.6.0 is not supported on
this platform` metadata warning; it is unrelated to vLLM or Gemma 4.

## Start Command

```bash
CUDA_VISIBLE_DEVICES=7 \
  /home/ubuntu/miniconda3/envs/verl_fsdp_gemma/bin/vllm serve \
  google/gemma-4-E4B-it \
  --host 127.0.0.1 \
  --port 8127 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.45 \
  --enforce-eager
```

The test server was stopped after validation.
