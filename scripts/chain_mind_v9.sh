#!/usr/bin/env bash
# Second queue: after the v8 run frees the GPUs, smoke the rewritten plan-B hook, then run v9.
#
# The first attempt patched `ppo/ray_trainer.py`, but main_ppo builds the v1 trainer, so the hook
# was dead code and v9 would have been an exact duplicate of v8 under a different experiment name.
# The gate below is what caught that, so it is repeated verbatim here: a clean exit is not enough,
# `rollout_aug/n_augmented` has to actually appear in the log.
set -uo pipefail

ROOT=/home/ubuntu/Project
LOGDIR="${ROOT}/logs/chain"
STATUS="${LOGDIR}/status_v9.txt"
mkdir -p "${LOGDIR}"

note() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${STATUS}"; }

wait_for_gpus() {
  local n
  while :; do
    # `pgrep -fc` prints 0 *and* exits non-zero on no match, which breaks `-eq`; use ps|grep -c.
    n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true)
    [[ "${n}" -eq 0 ]] && break
    sleep 300
  done
}

note "=== v9 queue armed (pid $$), waiting for the GPUs to clear ==="
wait_for_gpus
note "GPUs clear"

SMOKE_LOG="${LOGDIR}/stage3_v9_smoke2.log"
note "START v9 smoke (2 steps) -> ${SMOKE_LOG}"
TOTAL_STEPS=2 TEST_FREQ=1 SAVE_FREQ=1000 EXPERIMENT=mind_v9_smoke2_2step \
  bash "${ROOT}/scripts/run_mind_v9_aru_augment.sh" >"${SMOKE_LOG}" 2>&1
note "END   v9 smoke rc=$?"

if grep -q "rollout_aug/n_augmented" "${SMOKE_LOG}"; then
  AUG=$(grep -o "rollout_aug/n_augmented:[0-9.]*" "${SMOKE_LOG}" | tail -1)
  note "smoke OK: ${AUG}"
  if grep -qE "rollout_aug/n_augmented:0(\.0*)?$" <<<"${AUG}"; then
    note "ABORT: the hook ran but augmented 0 groups -- v9 would duplicate v8. Not running it."
    exit 1
  fi
  wait_for_gpus
  note "START v9 (400 steps) -> ${LOGDIR}/stage4_v9_aru_augment.log"
  bash "${ROOT}/scripts/run_mind_v9_aru_augment.sh" \
    >"${LOGDIR}/stage4_v9_aru_augment.log" 2>&1
  note "END   v9 rc=$?"
else
  note "ABORT: rollout_aug/* never appeared -- hook still not firing, v9 not run."
  exit 1
fi
note "=== v9 queue done ==="
