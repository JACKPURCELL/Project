#!/usr/bin/env bash
# MIND, resuming from step 100. Amazon is finished (400/400) and is not touched.
#
# The previous watchdog restarted a crash 46 times without progress and burned twelve hours. The data
# cursor is a pure function of the step, so a resume replays the exact prompt that did not fit and dies
# at the same step forever. Two changes make that impossible rather than survivable:
#   the trainer generates the group in chunks, capping the KV cache peak, and
#   it catches an out-of-memory batch, agrees across ranks that the batch is dropped, and moves on.
# So this watchdog only handles a process actually dying, and if that happens with an out-of-memory in
# the log it serialises generation completely before trying again.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
LOGD=$ROOT/logs/overnight
ENV=/home/ubuntu/miniconda3/envs/verl_fsdp_gemma
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export AMAZON_EMBEDDING_URL=http://127.0.0.1:8001
export MIND_NEWS_EMBEDDING_CACHE=$ROOT/data/processed/mind_qwen3_embedding_4b
WD=$LOGD/watchdog.log
OUT=$ROOT/checkpoints/gemma4_grpo_mind
LOG=$LOGD/gemma4_grpo_mind_400.log
DIR=$ROOT/data/processed/mind_candidate_aware_intent_next1_v7_balanced_400
CHUNK=2
say(){ echo "[wd4 $(date '+%m-%d %H:%M:%S')] $*" >> "$WD"; }
running(){ pgrep -f "[g]emma_grpo.py" >/dev/null; }
step_of(){ tail -1 "$OUT/history.jsonl" 2>/dev/null | grep -oE '"step": [0-9]+' | grep -oE '[0-9]+'; }

start(){
  local last resume=()
  last=$(ls -d "$OUT"/step_* 2>/dev/null | sed 's|.*step_||' | sort -n | tail -1)
  [ -n "${last:-}" ] && resume=(--resume-from "$OUT/step_$last")
  say "starting mind gen-chunk=$CHUNK ${resume[*]:-from scratch}"
  nohup "$ENV/bin/torchrun" --nproc_per_node=8 --master_port=29582 \
    "$ROOT/src/gemma_grpo.py" --ddp --task mind --data-dir "$DIR" --out "$OUT" \
    --max-prompt-len 14336 --batch-prompts 1 --group 4 --gen-chunk "$CHUNK" --micro 1 \
    --steps 400 --save-every 25 "${resume[@]}" >> "$LOG" 2>&1 &
  sleep 300
}

say "watchdog4 up; mind at step $(step_of)"
start
STALL=0; LAST=-1; DEATHS=0
while true; do
  sleep 300
  S=$(step_of); S=${S:-0}
  if [ "$S" -ge 400 ]; then say "mind reached step $S"; say "=== MIND DONE ==="; exit 0; fi
  if running; then
    if [ "$S" -eq "$LAST" ]; then STALL=$((STALL + 1)); else STALL=0; LAST=$S; DEATHS=0; fi
    if [ "$STALL" -ge 8 ]; then
      say "mind wedged at step $S for 40 min, restarting"
      for p in $(pgrep -f gemma_grpo.py); do kill -9 "$p" 2>/dev/null; done
      sleep 60; STALL=0; start
    fi
    continue
  fi
  DEATHS=$((DEATHS + 1))
  say "mind died at step $S (death $DEATHS)"
  if [ "$DEATHS" -ge 3 ]; then
    say "three deaths without progress; stopping rather than looping like last time"
    exit 1
  fi
  if tail -c 4000 "$LOG" | grep -qiE "OutOfMemory|CUDA error: out of memory"; then
    CHUNK=1; say "  out of memory; serialising generation (gen-chunk=1)"
  fi
  for p in $(pgrep -f gemma_grpo.py); do kill -9 "$p" 2>/dev/null; done
  sleep 45
  start
done
