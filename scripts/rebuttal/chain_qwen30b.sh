#!/usr/bin/env bash
# Qwen3-30B-A3B zero-shot on Beauty and MIND, per-intent and multi-intent single query.
#
# The paper claims a policy of at most 4B parameters, which invites the obvious question: does a
# much larger model make decomposition unnecessary? Beauty currently answers it only against Sonnet
# zero-shot, and MIND's limitations note that a larger zero-shot model is still ahead there. Running
# both arms at 30B answers it directly — if the margin survives at 30B it is not a small-model
# artefact, and if a 30B single query beats our trained 4B per-intent policy that is worth knowing
# before a reviewer finds it.
#
# dump_artifacts.py is reused unchanged so the rows, the sampling and the scoring are identical to
# the existing 4B dumps; only --checkpoint differs.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=Qwen/Qwen3-30B-A3B-Instruct-2507
say(){ echo "[30b $(date '+%H:%M:%S')] $*"; }

say "waiting for the download"
while ! grep -q "^DONE" logs/qwen30b/download.log 2>/dev/null; do
  grep -qE "Error|Traceback" logs/qwen30b/download.log 2>/dev/null && { say "FATAL: download failed"; exit 1; }
  sleep 60
done
say "download complete"

# One run at a time: the 30B needs four GPUs and the embedding server holds ~10.5G on each.
for spec in "amazon|perintent|base30b_perintent" \
            "amazon|singlemulti|base30b_single" \
            "mind|perintent|base30b_perintent" \
            "mind|singlemulti|base30b_single"; do
  IFS='|' read -r task mode arm <<< "$spec"
  out="results/rebuttal/raw/${task}__${arm}"
  if [ -f "${out}.jsonl" ]; then say "skip ${task} ${arm} (exists)"; continue; fi
  say "run ${task} ${arm}"
  CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/rebuttal/dump_artifacts.py \
    --task "$task" --arm "$arm" --mode "$mode" --checkpoint "$CK" \
    --out "$out" --tp 4 --gpu-mem 0.55 --max-tokens 1024 \
    `# 30B writes far more than 4B on the single-query prompt, which asks for four intents in
     # one paragraph: at the 384 default, 84.9%% of Beauty rows lost the closing tag and scored
     # zero. The cap is on the response, not the reward, so raising it changes no protocol.` \
    > "logs/qwen30b/${task}_${arm}.log" 2>&1 \
    && say "OK   ${task} ${arm}" || say "FAIL ${task} ${arm} (see logs/qwen30b/${task}_${arm}.log)"
done
say "ALL DONE"
