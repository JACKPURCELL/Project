#!/usr/bin/env bash
# Gemma 4 GRPO on Amazon Beauty 2023 then MIND, using the hand-written trainer rather than verl.
#
# Eight ranks at four prompts each is the published runs' batch of 32 prompts, four samples per prompt,
# 400 steps - the same budget the Qwen3-4B numbers were trained on. The policy is LoRA over the
# extracted Gemma 4 text tower, which is the one thing that is not like-for-like with those runs.
#
# A two-step smoke gates each dataset. verl spent two nights producing plausible-looking runs whose
# policy emitted random tokens, so nothing here starts 400 steps before seeing a generation parse.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
LOGD=$ROOT/logs/overnight; mkdir -p "$LOGD"
ENV=/home/ubuntu/miniconda3/envs/verl_fsdp_gemma
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export AMAZON_EMBEDDING_URL=http://127.0.0.1:8001
say(){ echo "[grpo $(date '+%m-%d %H:%M:%S')] $*"; }

# Each task's reward reads its own item embeddings from its own environment variable; passing the
# Amazon one to MIND leaves MIND's reward pointing at whatever default it has, which scores but scores
# the wrong catalogue.
launch(){   # task  data-dir  cache-var=path  out  log  extra...
  local task=$1 ddir=$2 cache=$3 out=$4 log=$5; shift 5
  env "$cache" \
  "$ENV/bin/torchrun" --nproc_per_node=8 --master_port=29571 \
    "$ROOT/src/gemma_grpo.py" --ddp --task "$task" --data-dir "$ddir" --out "$out" \
    --batch-prompts 4 --group 4 --micro 2 --steps 400 --save-every 50 "$@" > "$log" 2>&1
}

for SPEC in \
  "amazon|$ROOT/data/processed/amazon_multi_intent_balanced_400|AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/amazon_qwen3_embedding_4b|gemma4_grpo_amazon" \
  "mind|$ROOT/data/processed/mind_candidate_aware_intent_next1_v7_balanced_400|MIND_NEWS_EMBEDDING_CACHE=$ROOT/data/processed/mind_qwen3_embedding_4b|gemma4_grpo_mind"
do
  IFS='|' read -r TASK DDIR CACHE NAME <<< "$SPEC"
  OUT=$ROOT/checkpoints/$NAME
  say "$NAME smoke"
  launch "$TASK" "$DDIR" "$CACHE" "${OUT}_smoke" "$LOGD/${NAME}_smoke.log" --smoke 2
  if ! grep -q "SMOKE OK" "$LOGD/${NAME}_smoke.log"; then
    say "$NAME smoke failed, skipping - see $LOGD/${NAME}_smoke.log"
    grep -iE "Error|Traceback|SMOKE BAD" "$LOGD/${NAME}_smoke.log" | tail -3
    continue
  fi
  say "$NAME smoke passed, 400 steps"
  launch "$TASK" "$DDIR" "$CACHE" "$OUT" "$LOGD/${NAME}_400.log"
  say "$NAME finished at step $(tail -1 "$OUT/history.jsonl" 2>/dev/null | \
       "$ENV/bin/python" -c 'import sys,json;print(json.load(sys.stdin).get("step"))' 2>/dev/null)"
done
say "=== GEMMA GRPO DONE ==="
