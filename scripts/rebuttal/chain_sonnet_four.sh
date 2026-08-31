#!/usr/bin/env bash
# Sonnet zero-shot per-intent on the four replication catalogues, same script and prompts as the
# published Beauty row. Sequential across datasets so Bedrock is not hit with 64 concurrent calls.
# The bearer token is read from ~/.zshrc because this shell does not inherit the interactive one.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export AWS_BEARER_TOKEN_BEDROCK=$(grep -m1 '^export AWS_BEARER_TOKEN_BEDROCK=' ~/.zshrc | cut -d= -f2-)
PY=/home/ubuntu/miniconda3/envs/verl2/bin/python
mkdir -p logs/sonnet4 reports
say(){ echo "[sonnet4 $(date '+%m-%d %H:%M:%S')] $*"; }

for p in vg cl sp st; do
  say "$p start"
  AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/${p}_qwen3_embedding_4b \
  $PY scripts/eval_amazon_sonnet.py \
    --test-glob "data/processed/${p}_multi_intent/test-*.parquet" \
    --per-intent 512 --workers 16 \
    --cache reports/_${p}_sonnet_cache.jsonl --out reports/${p}_sonnet.md \
    > logs/sonnet4/${p}.log 2>&1
  say "$p rc=$? | $(grep -aE '^\| (personalized|complementary|trending|brand_loyalty|\*\*MACRO)' reports/${p}_sonnet.md 2>/dev/null | tr '\n' ' ' | cut -c1-160)"
done
say "ALL DONE"
