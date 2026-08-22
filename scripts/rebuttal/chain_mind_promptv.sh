#!/usr/bin/env bash
# Zero-shot prompt A/B on the v7 checkpoint before deciding whether to retrain.
#
# Retraining MIND costs about ten hours. Testing a prompt change costs fifteen minutes per variant
# on the same checkpoint, and the baseline reproduces the published per-intent table to four
# decimals, so a change that does nothing here is unlikely to be worth a training run. The baseline
# is re-run in the same batch rather than reused so all four arms pair exactly.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="${ROOT}/data/processed/mind_qwen3_embedding_4b"
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK="$ROOT/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf"
say(){ echo "[promptv $(date '+%H:%M:%S')] $*"; }
[ -d "$CK" ] || { say "FATAL: v7 checkpoint missing"; exit 1; }
curl -s -m 5 http://127.0.0.1:8001/v1/models >/dev/null || { say "FATAL: embedding server down"; exit 1; }

for arm in "base:data/processed/mind_candidate_aware_intent_next1_v7" \
           "noreader:data/processed/_promptv_noreader" \
           "hedge:data/processed/_promptv_hedge" \
           "entity:data/processed/_promptv_entity"; do
  lbl=${arm%%:*}; dir=${arm##*:}
  [ -f "reports/prompt_v2/${lbl}.md" ] && { say "skip $lbl"; continue; }
  say "EVAL $lbl"
  CUDA_VISIBLE_DEVICES=0,1 $PY scripts/eval_candidate_aware_testset.py --checkpoint "$CK" \
    --test-glob "$dir/test-*.parquet" --per-intent 512 --gpu-mem 0.40 \
    --label "$lbl" --out "reports/prompt_v2/${lbl}.md" \
    --dump-rows "reports/prompt_v2/${lbl}.rows.jsonl" \
    > "logs/promptv/${lbl}.log" 2>&1 \
    && say "OK $lbl" || say "FAIL $lbl"
done
say "ALL DONE"
