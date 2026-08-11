#!/usr/bin/env bash
# v10 retry. The first attempt reached step 49 and then died in verl's *validation* aggregation --
# np.mean over a list containing a None, which reports neither the metric name nor the step. That
# is now guarded in verl/trainer/ppo/metric_utils.py (drop Nones, print which key), so this rerun
# both survives it and tells us what was None. Waits for the overnight chain to finish first.
set -uo pipefail
ROOT=/home/ubuntu/Project; LOG=$ROOT/logs/chain; S=$LOG/status_v10retry.txt
mkdir -p "$LOG"; note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }
note "=== v10 retry armed (pid $$), waiting for the overnight chain ==="
while ! grep -q "overnight chain done" "$LOG/status_overnight.txt" 2>/dev/null; do sleep 300; done
while :; do n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true); [[ "$n" -eq 0 ]] && break; sleep 120; done
note "START v10 retry"
bash "$ROOT/scripts/run_mind_v10_v7reward_augment.sh" > "$LOG/stage16_v10_retry.log" 2>&1
note "END   v10 retry rc=$?  steps=$(grep -c 'step:[0-9]* - global_seqlen' "$LOG/stage16_v10_retry.log")"
