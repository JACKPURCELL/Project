#!/usr/bin/env bash
# INTENT-Q with a fifth intent: category_shift (target's fine category absent from the history).
#
# The four published rules fire on 45.2% of eligible targets (42.95% of the test split); the other
# 443,156 rows are dropped by `if not active: continue` and appear in no published number. 426,421
# of them — 96% — have exactly one shape: a target in a category the shopper has never bought from.
# Adding that as its own intent lifts coverage to 97.9% while leaving all four existing thresholds
# untouched, so this is a superset of the published setup rather than a revision of it.
#
# Budget: batch 40 over 5 intents keeps 8 rows per intent per batch, so at 400 steps each intent
# still gets exactly 3,200 rows — the published per-intent budget, with the fifth added on top.
# ppo_mini_batch 20 keeps two optimizer steps per batch, as 16 did for batch 32.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY2=/home/ubuntu/miniconda3/envs/verl2/bin/python
EXP=amazon_intentq5_400step
DATA=$ROOT/data/processed/amazon_multi_intent_5
BAL=$ROOT/data/processed/amazon_multi_intent_5_balanced_400
mkdir -p logs/grpo_intentq5/stdout
say(){ echo "[iq5 $(date '+%m-%d %H:%M:%S')] $*"; }

if [ ! -f "$DATA/stats.json" ]; then
  say "building the 5-intent dataset"
  $PY2 src/prepare_amazon_multi_intent_data.py --out_dir data/processed/amazon_multi_intent_5 \
    --with_category_shift > logs/grpo_intentq5/build_data.log 2>&1 \
    || { say "DATA BUILD FAILED"; exit 1; }
fi
say "dataset: $(grep -c . /dev/null; $PY2 -c "
import json;d=json.load(open('$DATA/stats.json'))['intent_counts']
print(', '.join(f'{k}={v}' for k,v in d.items() if k.startswith('train')))")"

if [ ! -f "$BAL/manifest_summary.json" ]; then
  say "building the balanced 400-step manifest (batch 40, 5 intents)"
  MANIFEST_INTENTS=personalized,complementary,trending,brand_loyalty,category_shift \
  $PY2 src/build_mind_balanced_grpo_manifest.py --input_dir "$DATA" --output_dir "$BAL" \
    --steps 400 --batch_size 40 --seed 20260716 --val_rows_per_intent 32 \
    > logs/grpo_intentq5/build_manifest.log 2>&1 || { say "MANIFEST FAILED"; exit 1; }
fi
say "manifest: $($PY2 -c "
import json;d=json.load(open('$BAL/manifest_summary.json'));print(d['rows'],'rows,',d['rows_per_intent'],'per intent')")"

while pgrep -f "[m]ain_ppo" >/dev/null || pgrep -f "[d]ump_artifacts.py" >/dev/null; do
  say "waiting for the GPUs to clear"; sleep 120
done
curl -s -m 5 http://127.0.0.1:8001/v1/models >/dev/null || { say "embedding server is down"; exit 1; }

say "training $EXP: 400 steps, 5 intents"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
DATA_DIR=$BAL \
AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/amazon_qwen3_embedding_4b \
CKPT=$ROOT/checkpoints/$EXP EXPERIMENT_NAME=$EXP \
LOG_DIR=$ROOT/logs/grpo_intentq5 \
TOTAL_TRAINING_STEPS=400 SAVE_FREQ=50 \
TRAIN_BATCH_SIZE=40 PPO_MINI_BATCH_SIZE=20 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_iq5 \
bash scripts/run_amazon_multi_intent_grpo.sh \
  trainer.total_epochs=1 trainer.max_actor_ckpt_to_keep=8 \
  > logs/grpo_intentq5/stdout/${EXP}.log 2>&1
rc=$?
say "training exited rc=$rc at step $(cat "$ROOT/checkpoints/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null)"
