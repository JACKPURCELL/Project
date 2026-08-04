#!/usr/bin/env bash
# Zero-shot Qwen3-4B-Thinking-2507 vs zero-shot Qwen3-4B-Instruct-2507, on all three datasets.
#
# This is the control the induced-thinking A/B could not provide. That experiment could only ask
# "does reasoning help a policy trained without it" (answer: no, and mostly by breaking its format).
# It could not ask whether the *task* benefits from reasoning at all, because our checkpoints have no
# thinking mode. Comparing a native thinker against our trained checkpoints would confound reasoning
# with GRPO, so the honest comparison is base vs base: same family, same size, same prompts, same
# protocol — one reasons natively, one cannot.
#
# Both arms are run here rather than citing the published base numbers, because this uses a reduced
# sample (below) and the balanced draw depends on --per-intent, so a 256/intent draw is a different
# sample than the first half of a 512/intent draw. Within this experiment the two arms are exact.
#
# Sample: reduced to keep wall-clock sane. Measured traces are ~5,200 tokens (13x our induced ones),
# so the thinking arm decodes ~5M tokens per dataset even at this size.
#
# Decoding: greedy, to match every other number in the project. Qwen's card recommends temperature
# 0.6 / top_p 0.95 for the thinking model, but measured on 16 ESCI rows greedy parsed 15/16 vs 14/16
# for the recommended sampling, so greedy costs nothing here and keeps the protocol constant.
set -uo pipefail
cd /home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/mind_qwen3_embedding_4b"
export AMAZON_EMBEDDING_URL="http://127.0.0.1:8001"
export ESCI_EMBEDDING_URL="http://127.0.0.1:8001"
mkdir -p logs reports/thinking
say() { echo "[native $(date +%H:%M:%S)] $*"; }

MEM=${GPU_MEM:-0.45}
THINKER=Qwen/Qwen3-4B-Thinking-2507
INSTRUCT=Qwen/Qwen3-4B-Instruct-2507
NPI=${NPI:-256}       # per intent, MIND + Amazon
NQ=${NQ:-200}         # queries, ESCI
BUDGET=${BUDGET:-8192}

mind() {  # $1 card, $2 checkpoint, $3 extra args, $4 tag
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_candidate_aware_testset.py \
    --checkpoint "$2" \
    --test-glob 'data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet' \
    --per-intent "$NPI" --gpu-mem "$MEM" $3 \
    --label "MIND zero-shot ($4)" --out "reports/thinking/native_mind_$4.md" \
    > "logs/native_mind_$4.log" 2>&1 \
    && say "  -> native_mind_$4.md" || say "  FAILED mind/$4"
}
amazon() {
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_amazon_multi_intent_testset.py \
    --checkpoint "$2" --per-intent "$NPI" --gpu-mem "$MEM" $3 \
    --label "Amazon zero-shot ($4)" --out "reports/thinking/native_amazon_$4.md" \
    > "logs/native_amazon_$4.log" 2>&1 \
    && say "  -> native_amazon_$4.md" || say "  FAILED amazon/$4"
}
esci() {
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_esci_multi_intent.py \
    --mode model --checkpoint "$2" --per-intent "$NQ" --gpu-mem "$MEM" $3 \
    --label "ESCI zero-shot ($4)" --out "reports/thinking/native_esci_$4.md" \
    > "logs/native_esci_$4.log" 2>&1 \
    && say "  -> native_esci_$4.md" || say "  FAILED esci/$4"
}

NATIVE="--think-parse --max-tokens $BUDGET"

say "6 runs: {mind,amazon,esci} x {instruct base, thinking base}, ${NPI}/intent (ESCI ${NQ} queries)"
mind   0 "$INSTRUCT" ""                              instruct &
amazon 1 "$INSTRUCT" ""                              instruct &
esci   2 "$INSTRUCT" ""                              instruct &
mind   3 "$THINKER"  "$NATIVE --max-model-len 24576" thinking &
amazon 4 "$THINKER"  "$NATIVE --max-model-len 16384" thinking &
esci   5 "$THINKER"  "$NATIVE --max-model-len 12288" thinking &
wait

say "done"
grep -H "MACRO\|Thinking:" reports/thinking/native_*.md 2>/dev/null
