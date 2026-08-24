#!/usr/bin/env bash
# Give the GPUs to the Amazon evaluation for one window, then put MIND back.
#
# MIND's 12k-token prompts leave about 10GB free on a card, not enough for even a small vLLM engine, so
# the two cannot share. MIND saves every 25 steps and its resume path is proven, so the cost of
# stepping aside is bounded by whatever it has run since its last save.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
LOGD=$ROOT/logs/overnight
OUT=$ROOT/checkpoints/gemma4_grpo_mind
WD=$LOGD/watchdog.log
say(){ echo "[pause $(date '+%H:%M:%S')] $*" | tee -a "$WD"; }
step_of(){ tail -1 "$OUT/history.jsonl" 2>/dev/null | grep -oE '"step": [0-9]+' | grep -oE '[0-9]+'; }
saved(){ ls -d "$OUT"/step_* 2>/dev/null | sed 's|.*step_||' | sort -n | tail -1; }
stop_trainers(){ for p in $(pgrep -f gemma_grpo.py); do kill -9 "$p" 2>/dev/null; done; }

BASE=$(saved); BASE=${BASE:-0}
say "waiting for MIND's next save (step $(step_of), last save $BASE)"
for _ in $(seq 1 60); do
  NOW=$(saved); NOW=${NOW:-0}
  [ "$NOW" -gt "$BASE" ] && break
  sleep 60
done
say "MIND saved at step $(saved); stopping it"
stop_trainers
sleep 75
say "free per card: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"

say "running the Amazon evaluation"
bash "$ROOT/scripts/rebuttal/run_gemma_amazon_eval.sh" > "$LOGD/gemma_amazon_eval.log" 2>&1
say "evaluation exited rc=$?"
sleep 45

say "restarting MIND from step $(saved)"
nohup bash "$ROOT/scripts/rebuttal/gemma_watchdog4.sh" > /dev/null 2>&1 &
say "=== PAUSE WINDOW DONE ==="
