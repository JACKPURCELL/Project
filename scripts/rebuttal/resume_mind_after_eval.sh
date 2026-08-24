#!/usr/bin/env bash
# Put MIND back on the GPUs as soon as the Amazon evaluation releases them.
set -uo pipefail
cd /home/ubuntu/Project
echo "[resume $(date '+%H:%M:%S')] waiting for the evaluation to finish"
while pgrep -f "[d]ump_artifacts.py" >/dev/null; do sleep 60; done
sleep 90
echo "[resume $(date '+%H:%M:%S')] GPUs free, restarting MIND"
nohup bash /home/ubuntu/Project/scripts/rebuttal/gemma_watchdog4.sh > /dev/null 2>&1 &
echo "[resume $(date '+%H:%M:%S')] watchdog4 relaunched"
