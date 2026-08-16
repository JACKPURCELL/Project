#!/usr/bin/env bash
# E1 — Beauty single-query baseline, stabilised, rerun to the same step as INTENT-Q.
#
# The reviewer's objection is that the two arms are read at different optimizer steps: INTENT-Q at
# 400, single-query at 240, because 400 has collapsed. That collapse is now diagnosed rather than
# assumed:
#   val format validity 0.977 (step 240) -> 0.109 (step 400); mean response length 61 -> 328 tokens
#   and on the 2,048-row test protocol, step 400 is 2048/2048 truncated, 0/2048 parsed, NDCG 0.0000
# The mechanism is that the reward has no length term at all: an over-long query is silently
# clipped to 220 words and scored normally, so drifting longer is free until the 384-token response
# cap swallows `</answer>` and the score falls off a cliff to zero.
#
# The stabiliser must therefore act on the RAW generation length, not on the parsed query. The
# first attempt penalised `parsed["length"]` and was structurally useless: `score_one` returns via
# `_zero` before the penalty is reached whenever the parse fails, so the penalty could never fire
# on the exact rollouts that cause the collapse (its validation value read 0.000 throughout). The
# same blind spot is why `too_long_rate` reads 0.000 at every step of the original run while format
# validity falls 0.977 -> 0.109.
#
# `resp_penalty_weight` charges a linear penalty on the raw response word count between 180 and
# 300 words, applied BEFORE the validity check, so an over-long unparseable rollout is penalised
# for its length as well as scoring zero. Default 0.0, so every published arm is unchanged.
#
# Weights chosen from magnitudes, not from outcomes. A healthy Beauty response is ~50 tokens (~41
# words); the collapse regime is ~328 tokens (~250 words); the cap is 384 tokens (~312 words). So
# the penalty is exactly zero over the whole normal range and only engages on the approach to the
# cap. A first attempt at weight 0.3 / start 120 was abandoned after 12 steps: its validation
# deduction was 58.5% of the reward source (0.0886 against a source of 0.1514), which would have
# trained a policy to be terse rather than accurate and produced a stabilised-but-useless baseline.
#
# OPEN DESIGN QUESTION, deliberately not resolved here — see results/rebuttal/E1_baseline/NOTES.md.
# Adding a stabiliser to the baseline ONLY means the two arms no longer differ by one variable;
# they differ by (decomposition + stabiliser). A symmetric version trains both arms with the same
# reward and costs 2 TR. A cheaper alternative that needs no new reward term at all is the
# checkpoint sweep: evaluate BOTH arms at every saved step on the 2,048-row protocol and publish
# the trajectories, which removes the "read at different steps" objection without inventing
# anything.
#
# HANDOFF §2a: CKPT and EXPERIMENT_NAME are separate; the launcher defaults CKPT to the *baseline*
# directory. Both are set. §2b: this family reads TOTAL_TRAINING_STEPS.
set -uo pipefail
ROOT=/home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
LOG=$ROOT/logs/rebuttal; S=$LOG/status_train_e1.txt
mkdir -p "$LOG"; cd "$ROOT"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

EXP=amazon_e1_lenpen_400step
note "=== E1 stabilised single-query start (pid $$) ==="
while :; do
  n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true)
  d=$(ps -eo cmd --no-headers | grep -c "[d]ump_artifacts.py" || true)
  [[ "$n" -eq 0 && "$d" -eq 0 ]] && break
  sleep 60
done
note "GPUs free, launching"

EXPERIMENT_NAME=$EXP \
CKPT=$ROOT/checkpoints/$EXP \
TOTAL_TRAINING_STEPS=400 \
SAVE_FREQ=40 \
bash scripts/run_amazon_single_query_multi_grpo.sh \
  ++reward.custom_reward_function.reward_kwargs.resp_penalty_weight=0.1 \
  ++reward.custom_reward_function.reward_kwargs.resp_penalty_start=180 \
  ++reward.custom_reward_function.reward_kwargs.resp_penalty_full=300 \
  >"$LOG/train_e1.log" 2>&1
note "  rc=$?"

# Gate on evidence, not rc: the penalty must actually be firing (non-zero len_penalty on some
# rollouts) and format validity at the last step must beat the 0.109 the unstabilised run reached.
J=$ROOT/logs/grpo_amazon_multi_intent/file/$EXP.jsonl
[[ -s "$J" ]] || J=$(ls -t "$ROOT"/logs/*/file/"$EXP".jsonl 2>/dev/null | head -1)
if [[ -n "${J:-}" && -s "$J" ]]; then
  note "  steps logged: $(wc -l < "$J")"
  note "  $(python - "$J" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
last = rows[-1]["data"]
fv = [float(v) for k, v in last.items() if k.endswith("/format_reward/mean@1")]
rl = last.get("response_length/mean")
lp = [float(v) for k, v in last.items() if k.endswith("/resp_penalty/mean@1")]
f = sum(fv)/len(fv) if fv else float("nan")
print(f"GATE step {rows[-1]['step']}: val format validity {f:.3f} (unstabilised step 400 = 0.109), "
      f"response length {float(rl):.0f} (was 328), mean len_penalty "
      f"{(sum(lp)/len(lp) if lp else float('nan')):.3f} (must be > 0 somewhere, or the "
      f"penalty never fired) -> "
      f"{'OK' if f > 0.5 else 'STILL COLLAPSED — report as such, do not retune'}")
PY
)"
else
  note "  FAILED: no file-logger output for $EXP"
fi
note "=== E1 done ==="
