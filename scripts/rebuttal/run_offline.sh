#!/usr/bin/env bash
# Regenerate every offline analysis from whatever artefacts are on disk. Idempotent, no GPU
# except the one dense matmul in the C/G groups, which runs on CPU if none is free.
set -uo pipefail
ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl2/bin/python
PLOT=/home/ubuntu/miniconda3/envs/plot/bin/python
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal:${PYTHONPATH:-}"
cd "$ROOT"
LOG=$ROOT/logs/rebuttal; mkdir -p "$LOG"
S=$LOG/status_offline.txt
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

EXTRA_amazon="b3_instr,g4_decompose,b2_t10_s0,b2_t10_s1,b2_t10_s2"
EXTRA_mind="b3_instr,g4_decompose,b2_t10_s0,b2_t10_s1,b2_t10_s2"
EXTRA_esci="b3_instr,g4_decompose,b2_t10_s0,b2_t10_s1,b2_t10_s2,b5_trivial"
EXTRA_esci_full=""

note "=== offline analyses ==="
"$PY" scripts/rebuttal/dataset_stats.py >"$LOG/off_stats.log" 2>&1
note "A3 dataset_stats + F1 rc=$?"

for t in amazon mind esci esci_full; do
  [[ -s "$ROOT/results/rebuttal/raw/${t}__intentq.jsonl" ]] || { note "SKIP $t (no intentq dump)"; continue; }
  eval "extra=\$EXTRA_$t"
  # keep only the extras that actually exist, so a missing control never kills the run
  present=""
  for e in ${extra//,/ }; do
    [[ -s "$ROOT/results/rebuttal/raw/${t}__${e}.jsonl" ]] && present="${present:+$present,}$e"
  done
  note "A1/A2/A3/B4 $t (extras: ${present:-none})"
  "$PY" scripts/rebuttal/a1_fusion_eval.py --task "$t" --boot 10000 --extra "$present" \
      >"$LOG/off_a1_$t.log" 2>&1
  note "  rc=$?"
  note "B/G controls $t"
  "$PY" scripts/rebuttal/b_controls.py --task "$t" >"$LOG/off_bctl_$t.log" 2>&1
  note "  rc=$?"
  [[ "$t" == "esci_full" ]] && continue
  note "C group $t"
  "$PY" scripts/rebuttal/c_group.py --task "$t" --boot 10000 >"$LOG/off_c_$t.log" 2>&1
  note "  rc=$?"
  note "G3/G5 $t"
  "$PY" scripts/rebuttal/g_group.py --task "$t" --fusion rrf60 >"$LOG/off_g_$t.log" 2>&1
  note "  rc=$?"
  note "F2 case studies $t"
  "$PY" scripts/rebuttal/f2_case_studies.py --task "$t" >"$LOG/off_f2_$t.log" 2>&1
  note "  rc=$?"
done

"$PLOT" scripts/rebuttal/f4_training_curves.py >"$LOG/off_f4.log" 2>&1
note "F4 curves rc=$?"
"$PY" scripts/rebuttal/f3_appendix.py >"$LOG/off_f3.log" 2>&1
note "F3 appendix rc=$?"
note "=== offline done ==="
