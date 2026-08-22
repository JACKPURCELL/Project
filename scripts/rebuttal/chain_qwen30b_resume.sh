#!/usr/bin/env bash
# Finish the 30B zero-shot sweep: the two single-query arms, at a response cap that fits the model.
#
# The first attempt ran every arm at the 4B protocol's 384-token cap. That is not binding for the
# per-intent arms (0.1% truncated, parse 99.9%), but the single-query prompt asks for four intents
# folded into one paragraph and the 30B writes far more than the 4B does there: 84.9% of Beauty's
# rows lost their closing tag and scored zero, which showed up as a spuriously huge decomposition
# margin. Those outputs are kept as *.TRUNCATED_BAD.jsonl rather than deleted.
#
# Raising the cap to 1024 removes the artefact without touching the protocol: scoring already
# truncates the query to 220 words, so a longer generation changes what the model may say, not how
# it is judged. The per-intent arms are not re-run because the cap never bound for them, and under
# greedy decoding a non-binding cap cannot change the output.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=Qwen/Qwen3-30B-A3B-Instruct-2507
say(){ echo "[30b $(date '+%H:%M:%S')] $*"; }

say "waiting for the in-flight arm to finish"
while pgrep -f "dump_artifacts.py" >/dev/null; do sleep 60; done
say "gpu free"

run(){   # task, arm, mode, extra args
  local task="$1" arm="$2" mode="$3"; shift 3
  local out="results/rebuttal/raw/${task}__${arm}"
  if [ -f "${out}.jsonl" ]; then say "skip ${task} ${arm} (exists)"; return 0; fi
  say "run ${task} ${arm}"
  CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/rebuttal/dump_artifacts.py \
    --task "$task" --arm "$arm" --mode "$mode" --checkpoint "$CK" \
    --out "$out" --tp 4 --gpu-mem 0.55 "$@" \
    > "logs/qwen30b/${task}_${arm}.log" 2>&1 \
    && say "OK   ${task} ${arm}" || say "FAIL ${task} ${arm}"
}

run amazon base30b_single    singlemulti --max-tokens 1024
run mind   base30b_single    singlemulti --max-tokens 1024
say "ALL DONE"
