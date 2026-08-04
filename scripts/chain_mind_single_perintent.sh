#!/usr/bin/env bash
# Re-score the two MIND single-query arms under the PER-INTENT protocol of the main results table,
# so §5.1 can carry real per-intent columns instead of `n/a` + a not-subtractable footnote.
#
# Same 512/intent balanced sample (seed 42) and same per-intent ground truth as
# eval_candidate_aware_testset.py; the only thing that changes is that the query comes from the
# single-query policy (one per impression, joined on impression_id) rather than from a per-intent
# prompt. Base and trained run back-to-back on two separate cards.
set -uo pipefail
cd /home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/mind_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[sq-perintent $(date +%H:%M:%S)] $*"; }

# The embedding server holds 10.5 GB on every card; this vLLM build gates startup on FREE memory,
# so pass an ABSOLUTE fraction of the 80 GB card, never current_usage + headroom.
#
# Do NOT lower this below ~0.40. Measured A/B on an identical 300-row sample, same weights and script:
#   0.40 -> KV cache 164,768 tok, 18/300 truncated, NDCG@10 0.368
#   0.24 -> KV cache  72,448 tok, 238/300 truncated, NDCG@10 0.038
# These prompts run 2.5k-11k tokens, so a small KV cache drives constant preemption/recompute and the
# greedy decode degenerates into run-on text that never closes `<answer>`. The result looks like a
# catastrophically bad policy rather than an under-provisioned engine.
MEM=${GPU_MEM:-0.40}

run() {  # $1 = card, $2 = checkpoint, $3 = label, $4 = out
  say "eval $3 on cuda:$1"
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/eval_mind_single_query_per_intent.py \
    --checkpoint "$2" --gpu-mem "$MEM" --per-intent 512 --max-tokens 384 \
    --label "$3" --out "$4" > "logs/$(basename "$4" .md).log" 2>&1 \
    && say "  -> $4" || say "  FAILED $3 (see logs/$(basename "$4" .md).log)"
}

mkdir -p logs
run 6 "Qwen/Qwen3-4B-Instruct-2507" \
      "base single-query (untrained)" \
      reports/mind_single_query_perintent_base.md &
run 7 "checkpoints/mind_single_query_multi_400step/global_step_400/actor/merged_hf" \
      "ours single-query trained (GRPO step 400)" \
      reports/mind_single_query_perintent_trained.md &
wait
say "both arms done"
grep -H "MACRO\|nat-freq" reports/mind_single_query_perintent_{base,trained}.md 2>/dev/null
