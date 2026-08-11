#!/usr/bin/env bash
# Serialised MIND queue: smoke-test the plan-B hook, then v8 (ARU only), then v9 (ARU + plan B).
#
# Strictly one trainer at a time -- these are 8-GPU runs and a second one would OOM the first.
# Stages wait for the GPUs to clear rather than killing anything.
#
#   stage 0  v9 for 2 steps under a throwaway name, to prove the rollout hook survives FSDP/multi-GPU
#            before an unattended 8-hour gap. If it fails, v9 is skipped but v8 still runs.
#   stage 1  v8  mind_v8_aru_400step            ARU reward, plan B off
#   stage 2  v9  mind_v9_aru_augment_400step    ARU reward, plan B on
set -uo pipefail

ROOT=/home/ubuntu/Project
LOGDIR="${ROOT}/logs/chain"
STATUS="${LOGDIR}/status.txt"
mkdir -p "${LOGDIR}"

note() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${STATUS}"; }

wait_for_gpus() {
  # `pgrep -fc` prints 0 *and* exits non-zero when nothing matches, which breaks `-eq` tests.
  local n
  while :; do
    n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true)
    [[ "${n}" -eq 0 ]] && break
    note "waiting: ${n} trainer process(es) still up"
    sleep 120
  done
}

run_stage() {
  local name="$1" log="$2"; shift 2
  wait_for_gpus
  note "START ${name}  -> ${log}"
  ( "$@" ) >"${log}" 2>&1
  local rc=$?
  note "END   ${name}  rc=${rc}"
  return ${rc}
}

note "=== chain start (pid $$) ==="

SMOKE_OK=1
TOTAL_STEPS=2 TEST_FREQ=1 SAVE_FREQ=1000 EXPERIMENT=mind_v9_smoke_2step \
  run_stage "stage0 v9 smoke (2 steps)" "${LOGDIR}/stage0_v9_smoke.log" \
  bash "${ROOT}/scripts/run_mind_v9_aru_augment.sh" || SMOKE_OK=0

if [[ ${SMOKE_OK} -eq 1 ]]; then
  # the hook is only proven if it actually fired
  if grep -q "rollout_aug/n_augmented" "${LOGDIR}/stage0_v9_smoke.log"; then
    note "smoke OK: rollout_aug metrics present"
  else
    note "smoke ran but rollout_aug/* never appeared -- treating plan B as broken, skipping v9"
    SMOKE_OK=0
  fi
fi

run_stage "stage1 v8 ARU only (400 steps)" "${LOGDIR}/stage1_v8_aru.log" \
  bash "${ROOT}/scripts/run_mind_v8_aru.sh"

if [[ ${SMOKE_OK} -eq 1 ]]; then
  run_stage "stage2 v9 ARU + plan B (400 steps)" "${LOGDIR}/stage2_v9_aru_augment.log" \
    bash "${ROOT}/scripts/run_mind_v9_aru_augment.sh"
else
  note "SKIPPED stage2 (v9): smoke test did not pass"
fi

note "=== chain done ==="
