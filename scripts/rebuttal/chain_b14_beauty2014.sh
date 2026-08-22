#!/usr/bin/env bash
# Beauty on the 2014 Amazon release (prefix b14), so our numbers can be read next to GLoSS,
# GPT4Rec, P5 and LlamaRec instead of only next to our own arms.
#
# The build already reproduces GLoSS Table 4 exactly: 22,363 users / 12,094 items / 198,371
# interactions / mean sequence 8.87. Their catalogue is the retrieval pool here (12,094, uncapped),
# which is the whole point: our 2023 Beauty pool is 43,982, and that 3.6x difference was enough on
# its own to explain the earlier R@5 gap.
#
# Everything else is our setting, unchanged: same four intent rules and thresholds, same prompts,
# same frozen Qwen3-Embedding-4B, same 480-token document truncation, same parser.
#
# Two evaluation scopes, in the order asked for:
#   1. rule-firing rows  - the scope every table in the paper uses;
#   2. all test targets  - one row per test purchase regardless of whether a rule fires, which is
#      the scope GLoSS uses (every test user), and therefore the only one that can be put next to
#      their R@5. Reported through the label-free protocol, so no intent label is read.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
BASE=Qwen/Qwen3-4B-Instruct-2507
TRAINED="$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf"
FUSIONS=zmax,rrf60,rrf10,interleave,budget_split
LOGD="$ROOT/logs/b14"; mkdir -p "$LOGD"
say(){ echo "[b14 $(date +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------- 1. retrieval index
if [ ! -f "$ROOT/data/processed/b14_qwen3_embedding_4b/item_embeddings.npy" ]; then
  say "building the 12,094-item index"
  $PY scripts/rebuttal/build_category_index.py --prefix b14 > "$LOGD/index.log" 2>&1 \
    || { say "index FAILED, see $LOGD/index.log"; exit 1; }
fi
say "index ready"

# ---------------------------------------------------------------- 2. intent annotation + prompts
prep(){   # out-suffix extra-flags
  local suf=$1; shift
  $PY src/prepare_category_multi_intent_data.py --prefix b14 \
      --out_dir "data/processed/b14${suf}_multi_intent" "$@" >> "$LOGD/prep.log" 2>&1 || return 1
  $PY src/prepare_category_single_query_data.py --prefix b14 \
      --out_dir "data/processed/b14${suf}_single_query" "$@" >> "$LOGD/prep.log" 2>&1 || return 1
}
if [ ! -d "$ROOT/data/processed/b14_multi_intent" ]; then
  say "annotating intents (rule-firing scope)"; prep "" || { say "prep FAILED"; exit 1; }
fi
if [ ! -d "$ROOT/data/processed/b14_all_multi_intent" ]; then
  say "annotating intents (all test targets)"; prep "_all" --all-targets || { say "prep FAILED"; exit 1; }
fi
say "datasets ready"
$PY - <<'EOF'
import json, pathlib
for p in ("b14_multi_intent", "b14_all_multi_intent"):
    s = pathlib.Path(f"/home/ubuntu/Project/data/processed/{p}/stats.json")
    if s.exists(): print(p, json.loads(s.read_text()))
EOF

# ---------------------------------------------------------------- 3. rule-firing scope
# Per-intent (oracle-routed) MACRO, the main-table protocol, base against our trained policy.
ti(){ say "perintent/single $1"; CUDA_VISIBLE_DEVICES=$4 $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix b14 --arm "$2" --checkpoint "$3" --label "$1" --n-per-intent 512 --gpu-mem 0.35 \
  > "$LOGD/$1.log" 2>&1 || say "$1 FAILED"; }
ti b14_base_perintent      perintent "$BASE"    0 &
ti b14_trained_perintent   perintent "$TRAINED" 1 &
ti b14_base_single         single    "$BASE"    2 &
ti b14_trained_single      single    "$TRAINED" 3 &
wait

# Label-free fusion on the same scope, all five strategies in one pass.
fu(){ say "fusion $2 ($1)"; CUDA_VISIBLE_DEVICES=$4 $PY scripts/rebuttal/category_fusion_eval.py \
  --prefix "$1" --index-prefix b14 --checkpoint "$3" --label "$2" --n-rows 2048 --seed 0 \
  --gpu-mem 0.35 --fusion "$FUSIONS" > "$LOGD/$2.log" 2>&1 || say "$2 FAILED"; }
fu b14     base_allfusion     "$BASE"    0 &
fu b14     trained_allfusion  "$TRAINED" 1 &
# ---------------------------------------------------------------- 4. all test targets (GLoSS scope)
fu b14_all base_allfusion     "$BASE"    2 &
fu b14_all trained_allfusion  "$TRAINED" 3 &
wait

say "DONE — results/rebuttal/fusion_b14{,_all}__*_allfusion.json and CATEGORY_TRANSFER-style dumps"
