#!/usr/bin/env bash
# v10 = the v7 reward exactly, plus plan B (one rollout per group replaced with query + keywords).
#
# Why this and not v9: over the pre-registered 300-400 plateau, ARU scored macro NDCG@10 0.3990 vs
# v7's 0.4220 -- a 0.0229 regression, several times the +-0.007/+-0.011 within-window spread. v9
# would measure plan B on top of that, so a null there would be ambiguous. v10 changes exactly one
# thing against the v7 numbers already on file: the injection.
#
#   stage A  2-step smoke under a throwaway name -- the plan-B hook has failed twice, once because
#            it was patched into the wrong trainer and once on a tensor-shape mismatch, and both
#            times a clean exit code hid it. The gate below requires the hook to have *fired*.
#   stage B  400 steps.
set -uo pipefail

ROOT=/home/ubuntu/Project
LOGDIR="${ROOT}/logs/chain"
STATUS="${LOGDIR}/status_v10.txt"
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

note "=== v10 chain start (pid $$) ==="
wait_for_gpus

SMOKE="${LOGDIR}/stage6_v10_smoke.log"
note "START v10 smoke (2 steps) -> ${SMOKE}"
TOTAL_STEPS=2 TEST_FREQ=1 SAVE_FREQ=1000 EXPERIMENT=mind_v10_smoke_2step \
  bash "${ROOT}/scripts/run_mind_v10_v7reward_augment.sh" >"${SMOKE}" 2>&1
rc=$?
note "END   v10 smoke rc=${rc}"

if [[ ${rc} -ne 0 ]]; then
  note "ABORT: smoke exited ${rc}. Not running the 400-step arm."
  tail -25 "${SMOKE}" | sed 's/\x1b\[[0-9;]*m//g' | tee -a "${STATUS}"
  exit 1
fi
if ! grep -q "rollout_aug/n_augmented" "${SMOKE}"; then
  note "ABORT: rollout_aug/* never appeared -- the hook did not fire. Not running the arm."
  exit 1
fi
AUG=$(grep -o "rollout_aug/n_augmented:[0-9.]*" "${SMOKE}" | tail -1)
if grep -qE ":0(\.0*)?$" <<<"${AUG}"; then
  note "ABORT: hook ran but augmented 0 groups (${AUG}) -- v10 would just be a v7 rerun."
  exit 1
fi
note "smoke OK: ${AUG}"
grep -o "rollout_aug/[a-z_]*:[0-9.]*" "${SMOKE}" | tail -7 | tee -a "${STATUS}"

wait_for_gpus
LOG="${LOGDIR}/stage7_v10_v7reward_augment.log"
note "START v10 (400 steps) -> ${LOG}"
bash "${ROOT}/scripts/run_mind_v10_v7reward_augment.sh" >"${LOG}" 2>&1
note "END   v10 rc=$?"
note "=== v10 chain done ==="
