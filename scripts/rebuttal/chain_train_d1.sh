#!/usr/bin/env bash
# D1 — matched pure-NDCG control on Beauty.
#
# ONE variable changes: the reward weights. `ndcg_weight 0.6 -> 1.0`, `auc_weight 0.4 -> 0.0`.
# Base model, intent set, retriever, data, seed, batch sizes, LR, KL, rollout.n, step budget and
# every other hyper-parameter are the launcher's defaults, i.e. identical to
# `checkpoints/amazon_multi_intent_400step`. The comparison arm therefore needs no re-run.
#
# HANDOFF §2a: CKPT and EXPERIMENT_NAME are *separate* variables and the launcher defaults CKPT to
# the BASELINE directory. Both are set below. If only EXPERIMENT_NAME were set, resume_mode=auto
# would find the baseline's global_step_400, declare training complete in zero seconds and exit 0.
# HANDOFF §2b: this script family reads TOTAL_TRAINING_STEPS, not TOTAL_STEPS.
set -uo pipefail
ROOT=/home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
LOG=$ROOT/logs/rebuttal; S=$LOG/status_train_d1.txt
mkdir -p "$LOG"; cd "$ROOT"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

EXP=amazon_d1_purendcg_400step
note "=== D1 pure-NDCG start (pid $$) ==="

# serialise behind every GPU consumer; never kill, only wait
while :; do
  n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true)
  d=$(ps -eo cmd --no-headers | grep -c "[d]ump_artifacts.py" || true)
  b=$(ps -eo cmd --no-headers | grep -c "[b]3_instruction_variants.py" || true)
  g=$(ps -eo cmd --no-headers | grep -c "[g]2_cross_retriever.py" || true)
  [[ "$n" -eq 0 && "$d" -eq 0 && "$b" -eq 0 && "$g" -eq 0 ]] && break
  sleep 60
done
note "GPUs free, launching"

EXPERIMENT_NAME=$EXP \
CKPT=$ROOT/checkpoints/$EXP \
TOTAL_TRAINING_STEPS=400 \
SAVE_FREQ=40 \
bash scripts/run_amazon_multi_intent_grpo.sh \
  ++reward.custom_reward_function.reward_kwargs.ndcg_weight=1.0 \
  ++reward.custom_reward_function.reward_kwargs.auc_weight=0.0 \
  >"$LOG/train_d1.log" 2>&1
note "  rc=$?"

# Gate on evidence the new reward path ran, not on the exit code (HANDOFF §2c): with auc_weight=0
# the validation score must equal ndcg + 0.02*format, so score and auc decouple. A run that
# silently kept the 0.6/0.4 weights fails this.
J=$ROOT/logs/grpo_amazon_multi_intent/file/$EXP.jsonl
if [[ -s "$J" ]]; then
  note "  steps logged: $(wc -l < "$J")"
  note "  $(python - "$J" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
last = rows[-1]["data"]
nd = [float(v) for k, v in last.items() if k.endswith("/retrieval_reward/mean@1")]
au = [float(v) for k, v in last.items() if k.endswith("/auc_reward/mean@1")]
sc = [float(v) for k, v in last.items() if k.endswith("/score/mean@1")]
if nd and sc:
    d = max(abs(s - n - 0.02) for s, n in zip(sc, nd))
    ok = "OK (pure NDCG active)" if d < 0.02 else "FAILED GATE (weights not applied?)"
    print(f"GATE step {rows[-1]['step']}: max |score - ndcg - 0.02| = {d:.4f} -> {ok}; "
          f"mean auc = {sum(au)/max(1,len(au)):.3f} (reported, unweighted)")
else:
    print("GATE: no validation metrics logged yet")
PY
)"
else
  note "  FAILED: no file-logger output at $J"
fi
note "=== D1 done ==="
