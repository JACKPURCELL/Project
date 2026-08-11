#!/usr/bin/env bash
# Overnight queue, strictly serial. Each arm changes ONE thing against v7, whose 300-400 plateau
# numbers are already on file (macro NDCG@10 0.4220 +-0.0072), so each is a single-variable read.
#
#   v10  v7 reward + plan B          the keyword-injection arm. Verified working: 48/48 slot-3
#                                    rollouts in the smoke dump end in exactly the expected
#                                    keywords, after seven failed attempts at post-hoc mutation.
#   v11  norm_adv_by_std_in_grpo=0   the Dr. GRPO correction. 29.6% of v7 groups have identical
#                                    rewards across all rollouts and median within-group std is
#                                    0.0201, so dividing by std amplifies the weakest signal.
#   v13  rollout.n 4 -> 8            NOT the dynamic sampling that was asked for -- this verl has
#                                    no `algorithm.filter_groups`, and patching verl unattended
#                                    after a day of failed patches is not worth it. Config-only
#                                    attack on the same 29.6%: more samples make an all-equal
#                                    group rarer. Doubles rollout cost. Kill it if you would
#                                    rather wait and do the real thing.
#
# Never kills anything: each arm waits for the GPUs to clear on its own.
set -uo pipefail

ROOT=/home/ubuntu/Project
LOGDIR="${ROOT}/logs/chain"
STATUS="${LOGDIR}/status_overnight.txt"
mkdir -p "${LOGDIR}"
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

run () {                      # run <label> <script> <logname>
  wait_for_gpus
  note "START $1 -> ${LOGDIR}/$3.log"
  bash "${ROOT}/scripts/$2" >"${LOGDIR}/$3.log" 2>&1
  note "END   $1 rc=$?  (steps completed: $(grep -c 'step:[0-9]* - global_seqlen' "${LOGDIR}/$3.log"))"
}

note "=== overnight chain start (pid $$) ==="
run "v10 v7reward+planB" run_mind_v10_v7reward_augment.sh stage13_v10
run "v11 no-std-norm"    run_mind_v11_nostdnorm.sh        stage14_v11
run "v13 n=8"            run_mind_v13_n8.sh               stage15_v13
note "=== overnight chain done ==="
