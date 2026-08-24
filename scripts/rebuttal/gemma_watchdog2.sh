#!/usr/bin/env bash
# Watches the Gemma GRPO runs, restarts them when they die, and starts MIND once Amazon is done.
#
# A restart resumes from the newest LoRA adapter the trainer saved, so a crash costs at most
# --save-every steps rather than the whole run. An out-of-memory restart also halves the micro-batch:
# peak memory is set by the longest prompt in a batch and several cards already sit at 75 of 82GB.
#
# Never edit this file while it runs. bash reads a script by byte offset, so changing its length makes
# it resume in the middle of the wrong line - which is how the previous runner had to be killed.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
LOGD=$ROOT/logs/overnight; mkdir -p "$LOGD"
ENV=/home/ubuntu/miniconda3/envs/verl_fsdp_gemma
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export AMAZON_EMBEDDING_URL=http://127.0.0.1:8001
WD=$LOGD/watchdog.log
say(){ echo "[wd $(date '+%m-%d %H:%M:%S')] $*" >> "$WD"; }

running(){ pgrep -f "[g]emma_grpo.py" >/dev/null; }
step_of(){ tail -1 "$1/history.jsonl" 2>/dev/null | grep -oE '"step": [0-9]+' | grep -oE '[0-9]+'; }

start(){   # task  data-dir  cache-assignment  out  log  micro
  local task=$1 ddir=$2 cache=$3 out=$4 log=$5 micro=$6
  local last resume=()
  last=$(ls -d "$out"/step_* 2>/dev/null | sed 's|.*step_||' | sort -n | tail -1)
  [ -n "${last:-}" ] && resume=(--resume-from "$out/step_$last")
  say "starting $task micro=$micro ${resume[*]:-from scratch}"
  nohup env "$cache" "$ENV/bin/torchrun" --nproc_per_node=8 --master_port=29571 \
    "$ROOT/src/gemma_grpo.py" --ddp --task "$task" --data-dir "$ddir" --out "$out" \
    --batch-prompts 4 --group 4 --micro "$micro" --steps 400 --save-every 50 "${resume[@]}" \
    >> "$log" 2>&1 &
  sleep 180
}

AM_OUT=$ROOT/checkpoints/gemma4_grpo_amazon
AM_LOG=$LOGD/gemma4_grpo_amazon_400.log
AM_DIR=$ROOT/data/processed/amazon_multi_intent_balanced_400
AM_CACHE=AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/amazon_qwen3_embedding_4b

MD_OUT=$ROOT/checkpoints/gemma4_grpo_mind
MD_LOG=$LOGD/gemma4_grpo_mind_400.log
MD_DIR=$ROOT/data/processed/mind_candidate_aware_intent_next1_v7_balanced_400
MD_CACHE=MIND_NEWS_EMBEDDING_CACHE=$ROOT/data/processed/mind_qwen3_embedding_4b

say "watchdog up; amazon at step $(step_of "$AM_OUT")"
AM_MICRO=2; MD_MICRO=2
PHASE=amazon
STALL=0; LAST=-1

while true; do
  sleep 300
  if [ "$PHASE" = amazon ]; then OUT=$AM_OUT; LOG=$AM_LOG; else OUT=$MD_OUT; LOG=$MD_LOG; fi
  S=$(step_of "$OUT"); S=${S:-0}

  if [ "$S" -ge 400 ]; then
    say "$PHASE reached step $S"
    if [ "$PHASE" = amazon ]; then
      while running; do sleep 60; done
      PHASE=mind; STALL=0; LAST=-1
      start mind "$MD_DIR" "$MD_CACHE" "$MD_OUT" "$MD_LOG" "$MD_MICRO"
      continue
    fi
    say "=== ALL DONE ==="; exit 0
  fi

  if running; then
    # a live process that has not advanced in 25 minutes is wedged, not slow: a step takes ~70s
    if [ "$S" -eq "$LAST" ]; then STALL=$((STALL + 1)); else STALL=0; LAST=$S; fi
    if [ "$STALL" -ge 5 ]; then
      say "$PHASE wedged at step $S for 25 min, killing to restart"
      pkill -f "gemma_grpo.py"; sleep 30; STALL=0
    fi
    continue
  fi

  say "$PHASE died at step $S"
  M=$AM_MICRO; [ "$PHASE" = mind ] && M=$MD_MICRO
  if tail -c 4000 "$LOG" | grep -qiE "out of memory|OutOfMemoryError"; then
    M=1
    if [ "$PHASE" = amazon ]; then AM_MICRO=1; else MD_MICRO=1; fi
    say "  out of memory; restarting with micro=1"
  else
    tail -c 2000 "$LOG" | grep -iE "Error|Traceback" | tail -2 >> "$WD"
  fi
  if [ "$PHASE" = amazon ]; then
    start amazon "$AM_DIR" "$AM_CACHE" "$AM_OUT" "$AM_LOG" "$M"
  else
    start mind "$MD_DIR" "$MD_CACHE" "$MD_OUT" "$MD_LOG" "$M"
  fi
done
