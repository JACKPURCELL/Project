#!/usr/bin/env bash
# Thinking vs no-thinking A/B on the three trained multi-intent policies.
#
# Both arms are re-run here rather than citing the numbers already in the report, so control and
# thinking differ ONLY in the two things under test (the induced reasoning phase and the token
# budget) and share one code path, one sample and one parser.
#
# Why thinking has to be *induced* rather than switched on: all three policies are GRPO'd from
# `Qwen3-4B-Instruct-2507`, the non-thinking half of the 2507 split. Its chat template has no
# `enable_thinking` variable at all (the kwarg our scripts have always passed was silently dropped),
# so `--thinking` appends an explicit instruction AND seeds the response with `<think>\n`. Measured on
# MIND v7: prefix alone changes nothing but breaks the trained `<answer>` format (0/16 parse);
# instruction alone is ignored; both together give a real 580-token trace at 16/16 parse.
# See src/thinking_eval.py.
#
# Token budget: control keeps the trained 384; thinking gets 2048, since a 580-token trace would be
# truncated by 384 and the strict parser would score it 0 — measuring the cap, not the reasoning.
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
say() { echo "[think-ab $(date +%H:%M:%S)] $*"; }

# Long-context evals need a real KV cache. Measured: at 0.24 the MIND prompts (2.5k-11k tokens)
# thrash, generations run on, and NDCG@10 reads 0.038 instead of 0.368. Thinking adds ~2k of decode
# on top, so do not lower this.
MEM=${GPU_MEM:-0.45}

MIND=checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf
AMZN=checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf
ESCI=checkpoints/esci_multi_intent_400step/global_step_400/actor/merged_hf

mind() {  # $1 = card, $2 = "" | --thinking, $3 = tag
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_candidate_aware_testset.py \
    --checkpoint "$MIND" \
    --test-glob 'data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet' \
    --per-intent 512 --gpu-mem "$MEM" $2 \
    --label "MIND v7 step400 ($3)" \
    --out "reports/thinking/mind_$3.md" > "logs/think_mind_$3.log" 2>&1 \
    && say "  -> reports/thinking/mind_$3.md" || say "  FAILED mind/$3 (logs/think_mind_$3.log)"
}

amazon() {
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_amazon_multi_intent_testset.py \
    --checkpoint "$AMZN" --per-intent 512 --gpu-mem "$MEM" $2 \
    --label "Amazon multi-intent step400 ($3)" \
    --out "reports/thinking/amazon_$3.md" > "logs/think_amazon_$3.log" 2>&1 \
    && say "  -> reports/thinking/amazon_$3.md" || say "  FAILED amazon/$3 (logs/think_amazon_$3.log)"
}

esci() {
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_esci_multi_intent.py \
    --mode model --checkpoint "$ESCI" --per-intent 400 --gpu-mem "$MEM" $2 \
    --label "ESCI multi-intent step400 ($3)" \
    --out "reports/thinking/esci_$3.md" > "logs/think_esci_$3.log" 2>&1 \
    && say "  -> reports/thinking/esci_$3.md" || say "  FAILED esci/$3 (logs/think_esci_$3.log)"
}

say "control arms (max_tokens=384)"
mind 0 "" control &
amazon 1 "" control &
esci 2 "" control &
wait

say "thinking arms (instruction + <think> prefix, max_tokens=2048)"
mind 0 --thinking thinking &
amazon 1 --thinking thinking &
esci 2 --thinking thinking &
wait

say "all six runs done"
for d in mind amazon esci; do
  echo "########## $d"
  grep -H "MACRO\|Thinking:" reports/thinking/${d}_control.md reports/thinking/${d}_thinking.md 2>/dev/null
done
