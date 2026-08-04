#!/usr/bin/env bash
# Re-run both thinking experiments with per-row dumps, so truncated rows can be removed from BOTH
# arms over an identical row set (a paired comparison) instead of each arm being divided by its own
# parse rate — which silently discounts whichever arm truncates more.
#
# Same checkpoints, samples, budgets and seeds as the runs these replace, so the aggregate numbers
# should reproduce; only the per-row JSONL is new.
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
mkdir -p logs reports/thinking/rows
say() { echo "[rowdump $(date +%H:%M:%S)] $*"; }
MEM=${GPU_MEM:-0.45}
R=reports/thinking/rows

MIND_CK=checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf
AMZN_CK=checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf
ESCI_CK=checkpoints/esci_multi_intent_400step/global_step_400/actor/merged_hf
THINKER=Qwen/Qwen3-4B-Thinking-2507
INSTRUCT=Qwen/Qwen3-4B-Instruct-2507

mind()   { CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_candidate_aware_testset.py --checkpoint "$2" \
             --test-glob 'data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet' \
             --per-intent "$3" --gpu-mem "$MEM" $4 --dump-rows "$R/$5.jsonl" \
             --label "$5" --out "reports/thinking/rd_$5.md" > "logs/rd_$5.log" 2>&1 \
             && say "  -> $5" || say "  FAILED $5"; }
amazon() { CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_amazon_multi_intent_testset.py --checkpoint "$2" \
             --per-intent "$3" --gpu-mem "$MEM" $4 --dump-rows "$R/$5.jsonl" \
             --label "$5" --out "reports/thinking/rd_$5.md" > "logs/rd_$5.log" 2>&1 \
             && say "  -> $5" || say "  FAILED $5"; }
esci()   { CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_esci_multi_intent.py --mode model --checkpoint "$2" \
             --per-intent "$3" --gpu-mem "$MEM" $4 --dump-rows "$R/$5.jsonl" \
             --label "$5" --out "reports/thinking/rd_$5.md" > "logs/rd_$5.log" 2>&1 \
             && say "  -> $5" || say "  FAILED $5"; }

# ---- experiment 1: induced thinking on our trained policies (512/intent, 400 ESCI queries) ----
say "induced arms"
mind   0 "$MIND_CK" 512 ""           mind_control   &
mind   1 "$MIND_CK" 512 "--thinking" mind_thinking  &
amazon 2 "$AMZN_CK" 512 ""           amazon_control &
amazon 3 "$AMZN_CK" 512 "--thinking" amazon_thinking &
esci   4 "$ESCI_CK" 400 ""           esci_control   &
esci   5 "$ESCI_CK" 400 "--thinking" esci_thinking  &
wait
say "induced done"

# ---- experiment 2: native thinker vs instruct, zero-shot (256/intent, 200 ESCI queries) ----
NATIVE="--think-parse --max-tokens 8192"
say "native arms"
mind   0 "$INSTRUCT" 256 ""                                     native_mind_instruct   &
mind   1 "$THINKER"  256 "$NATIVE --max-model-len 24576"        native_mind_thinking   &
amazon 2 "$INSTRUCT" 256 ""                                     native_amazon_instruct &
amazon 3 "$THINKER"  256 "$NATIVE --max-model-len 16384"        native_amazon_thinking &
esci   4 "$INSTRUCT" 200 ""                                     native_esci_instruct   &
esci   5 "$THINKER"  200 "$NATIVE --max-model-len 12288"        native_esci_thinking   &
wait
say "native done"

$PY scripts/compare_no_truncation.py --experiment induced --out reports/thinking/NOTRUNC_INDUCED.md
$PY scripts/compare_no_truncation.py --experiment native  --out reports/thinking/NOTRUNC_NATIVE.md
say "all done"
