#!/usr/bin/env bash
# Amazon Beauty + ARU. Smoke 2 steps first -- the anchored-utility path has never executed against
# the Amazon reward, and a clean exit code is not proof the new reward was actually used.
#
# Why Amazon and not MIND for this reward: the diagnosis ARU was built for is false on MIND and true
# here. MIND has 67% of rows INSIDE k=10 so its NDCG term is alive; Amazon has 67% PAST k=500, where
# that term is identically zero and only the linear AUC gives gradient. Measured on each policy's own
# rank distribution, ARU moves the reward spread 0.404 -> 0.333 on MIND (worse) and 0.165 -> 0.286 on
# Amazon (+73%). MIND was the wrong place to test it.
#
# Pre-registered read, decided before the run: recall@100 (baseline 0.1895) and median rank (2,592)
# are primary. NDCG@10 is 0.0358 with 93% of targets outside the top ten -- it cannot see a change of
# any plausible size, and judging by it is how the MIND round produced four uninformative results.
set -uo pipefail
ROOT=/home/ubuntu/Project; LOG=$ROOT/logs/chain; S=$LOG/status_amazon_aru.txt
mkdir -p "$LOG"; note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }
wait_gpu(){ while :; do n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true); [[ "$n" -eq 0 ]] && break; sleep 120; done; }

note "=== amazon ARU chain start (pid $$) ==="
wait_gpu
SMOKE=$LOG/amazon_aru_smoke.log
note "START smoke (2 steps)"
TOTAL_TRAINING_STEPS=2 SAVE_FREQ=1000 EXPERIMENT_NAME=amazon_aru_smoke_2step \
  bash "$ROOT/scripts/run_amazon_aru.sh" >"$SMOKE" 2>&1
rc=$?; note "END smoke rc=$rc steps=$(grep -c 'step:[0-9]* - global_seqlen' "$SMOKE")"
if [[ $rc -ne 0 ]]; then
  note "ABORT: smoke failed. $(tail -4 "$SMOKE" | sed 's/\x1b\[[0-9;]*m//g' | tr '\n' ' ' | cut -c1-220)"; exit 1
fi
# the reward must actually be ARU: `aru` is logged separately and stays 0 on the untouched path
if ! grep -q "aru/mean" "$SMOKE"; then
  note "ABORT: no 'aru' metric in the smoke log -- the anchored path did not run."; exit 1
fi
note "smoke OK: $(grep -o 'aru/mean@1:np.float64([0-9.]*)' "$SMOKE" | tail -1)"

wait_gpu
note "START amazon ARU (400 steps)"
bash "$ROOT/scripts/run_amazon_aru.sh" >"$LOG/amazon_aru_400.log" 2>&1
note "END rc=$? steps=$(grep -c 'step:[0-9]* - global_seqlen' "$LOG/amazon_aru_400.log")"
note "=== done ==="
