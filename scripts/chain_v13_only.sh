#!/usr/bin/env bash
# v13 only. v10 is already running (orphaned from the previous orchestrator when the queue was
# reordered -- the trainer survived, which is what matters); re-queuing it here would run it twice.
set -uo pipefail
ROOT=/home/ubuntu/Project; LOG=$ROOT/logs/chain; S=$LOG/status_v13.txt
mkdir -p "$LOG"; note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }
note "=== v13 queue armed (pid $$), waiting for v10 to release the GPUs ==="
while :; do n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true); [[ "$n" -eq 0 ]] && break; sleep 120; done
note "START v13 n=8"
bash "$ROOT/scripts/run_mind_v13_n8.sh" > "$LOG/stage17_v13.log" 2>&1
rc=$?; st=$(grep -c 'step:[0-9]* - global_seqlen' "$LOG/stage17_v13.log")
note "END   v13 rc=$rc steps=$st"
[[ "$st" -lt 300 ]] && note "      ^ under 300 steps: not enough for the 300-400 plateau comparison."
note "=== done ==="
