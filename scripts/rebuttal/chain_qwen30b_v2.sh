#!/usr/bin/env bash
# 30B zero-shot, re-run with bounded vLLM concurrency.
#
# The first sweep is discarded (kept under raw/BAD_30b_unbounded_concurrency/). Qwen3-30B-A3B is a
# 128-expert MoE, and past a few hundred concurrent sequences it runs away into the token cap on
# most rows: an isolation test on identical prompts gave 0/128 hitting the cap and 448/512 hitting
# it, with concurrency the only difference. Greedy decoding is supposed to be batch-invariant, so
# this is a kernel-level defect (vLLM reports no tuned fused-MoE config for E=128,N=384 on A100),
# not a property of the model — at low concurrency the same prompts produce clean 80-130 token
# answers. The per-intent arms are re-run too: they parsed at 99.9% under the bad configuration,
# but parsing is not evidence the content was right, and they ran 8,192 prompts at once.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=Qwen/Qwen3-30B-A3B-Instruct-2507
say(){ echo "[30b2 $(date '+%H:%M:%S')] $*"; }
while pgrep -f "dump_artifacts.py" >/dev/null; do sleep 60; done
for spec in "amazon|perintent|base30b_perintent" "amazon|singlemulti|base30b_single" \
            "mind|perintent|base30b_perintent"   "mind|singlemulti|base30b_single"; do
  IFS='|' read -r task mode arm <<< "$spec"
  out="results/rebuttal/raw/${task}__${arm}"
  [ -f "${out}.jsonl" ] && { say "skip ${task} ${arm}"; continue; }
  say "run ${task} ${arm}"
  CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/rebuttal/dump_artifacts.py \
    --task "$task" --arm "$arm" --mode "$mode" --checkpoint "$CK" \
    --out "$out" --tp 4 --gpu-mem 0.55 --max-num-seqs 64 --max-tokens 512 \
    > "logs/qwen30b/v2_${task}_${arm}.log" 2>&1 \
    && say "OK   ${task} ${arm}" || say "FAIL ${task} ${arm}"
done
say "ALL DONE"
