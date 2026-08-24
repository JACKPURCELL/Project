#!/usr/bin/env bash
# One compact status line every five minutes, so a check is a single cheap read rather than a sweep
# over four logs. Records what matters: whether MIND is advancing, whether its parse rate collapsed,
# and how many batches it dropped for memory.
#
# Counts come from `pgrep -f ... | wc -l`, not `pgrep -fc ... || echo 0`: with no match pgrep prints
# its own zero and exits 1, so the fallback appends a second zero and the line breaks in half.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
F=$ROOT/logs/overnight/status.log
field(){ grep -oE "\"$2\": [0-9.]+" <<< "$1" | head -1 | grep -oE "[0-9.]+$"; }
n(){ pgrep -f "$1" | wc -l | tr -d ' '; }
while true; do
  L=$(tail -1 "$ROOT/checkpoints/gemma4_grpo_mind/history.jsonl" 2>/dev/null || echo "")
  S=$(field "$L" step); P=$(field "$L" parse); R=$(field "$L" reward); O=$(field "$L" skipped_oom)
  printf '%s mind step=%s parse=%s reward=%.4f oom=%s | trainers=%s eval=%s wd=%s | gpu=%s\n' \
    "$(date '+%m-%d %H:%M:%S')" "${S:--}" "${P:--}" "${R:-0}" "${O:--}" \
    "$(n '[g]emma_grpo.py')" "$(n '[d]ump_artifacts.py')" "$(n '[g]emma_watchdog4')" \
    "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd, -)" >> "$F"
  sleep 300
done
