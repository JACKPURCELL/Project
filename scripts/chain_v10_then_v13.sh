#!/usr/bin/env bash
# Reordered queue: v10 (plan B) before v13 (n=8). Waits for v11 to release the GPUs.
#
# Why this order. Both remaining arms attack the same measurement -- 29.6% of v7's uid groups have
# identical rewards across all rollouts and contribute no gradient -- but only one of them has
# independent evidence behind it:
#
#   v10  v7 reward + plan B. The offline concat study it implements is held-out and controlled:
#        macro +0.0254, and +0.0483 on `personalized` specifically, with another reader's keywords
#        scoring negative and raw leading text scoring ~0. The hook is verified working (48/48
#        slot-3 rollouts in the smoke dump end in exactly the expected keywords).
#
#   v13  rollout.n 4 -> 8. Reasoning only. Two earlier config changes derived from the same style
#        of reasoning both lost to plain v7 -- ARU (-0.0229 macro) and no-std-norm (-0.0207) -- and
#        the per-intent pattern refuted the mechanism outright: `trending` has the MOST zero-variance
#        groups (40.8%) yet was the only intent no-std-norm helped. So this one runs second.
#
# Never kills anything; each arm waits for the GPUs to clear on its own.
set -uo pipefail

ROOT=/home/ubuntu/Project
LOG="${ROOT}/logs/chain"
STATUS="${LOG}/status_v10_v13.txt"
mkdir -p "${LOG}"
note() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${STATUS}"; }

wait_for_gpus() {
  local n
  while :; do
    # `pgrep -fc` prints 0 *and* exits non-zero on no match, which breaks `-eq`; use ps|grep -c.
    n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true)
    [[ "${n}" -eq 0 ]] && break
    sleep 120
  done
}

run() {   # run <label> <script> <logname>
  wait_for_gpus
  note "START $1 -> ${LOG}/$3.log"
  bash "${ROOT}/scripts/$2" >"${LOG}/$3.log" 2>&1
  local rc=$? steps
  steps=$(grep -c 'step:[0-9]* - global_seqlen' "${LOG}/$3.log")
  note "END   $1 rc=${rc}  steps=${steps}"
  # The comparison window is steps 300-400; anything short of that cannot produce a result, so say
  # so here rather than leaving it to be discovered later in the log. The queue continues either
  # way -- a failed arm must not hold up the next one.
  if [[ "${steps}" -lt 300 ]]; then
    note "      ^ only ${steps} steps: NOT enough for the 300-400 plateau comparison. Moving on."
  fi
}

note "=== v10-then-v13 queue armed (pid $$), waiting for v11 to finish ==="
run "v10 v7reward+planB" run_mind_v10_v7reward_augment.sh stage16_v10
run "v13 n=8"            run_mind_v13_n8.sh               stage17_v13
note "=== queue done ==="
