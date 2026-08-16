#!/usr/bin/env bash
# Steam: index, intent rows, then the transfer probe once the GPU is free.
#
# Only the transfer arms (test C) run — no Steam training yet. The question this answers first is
# whether the method survives a dataset whose documents are 206 characters instead of Beauty's
# 1,102, because our lanes generate different facets to match against document text and Steam's
# documents are title + tags + publisher with no description. If the decomposition margin
# disappears here, that is a property of the data worth stating, and training would not change it.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY2=/home/ubuntu/miniconda3/envs/verl2/bin/python
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
BEAUTY="$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf"
say(){ echo "[st $(date +%H:%M:%S)] $*"; }

if [ ! -f data/processed/st_qwen3_embedding_4b/item_embeddings.npy ]; then
  say "index (15,130 short docs)"
  PYTHONPATH=src $PY2 scripts/rebuttal/build_category_index.py --prefix st || exit 1
fi
if [ ! -d data/processed/st_multi_intent ]; then
  say "intent rows"
  PYTHONPATH=src $PY2 src/prepare_category_multi_intent_data.py --prefix st || exit 1
  PYTHONPATH=src $PY2 src/prepare_category_single_query_data.py --prefix st || exit 1
fi

say "waiting for the GPU (Sports training)..."
while pgrep -f "run_amazon_multi_intent_grpo" >/dev/null \
   || pgrep -f "category_transfer_eval" >/dev/null; do sleep 120; done

run(){ say "eval $1"; CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix st --arm "$2" --checkpoint "$3" --label "$1" --n-per-intent 512 || say "$1 FAILED"; }
run base_single             single    "Qwen/Qwen3-4B-Instruct-2507"
run base_perintent          perintent "Qwen/Qwen3-4B-Instruct-2507"
run beautytrained_single    single    "$BEAUTY"
run beautytrained_perintent perintent "$BEAUTY"
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_report.py --prefix st || true
say "DONE — results/rebuttal/CATEGORY_TRANSFER_st.md"
