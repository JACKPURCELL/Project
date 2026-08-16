#!/usr/bin/env bash
# Everything that still needs a GPU, in one queue with a single owner, ending with the training run.
#   B3 instruction variants (embedding only) -> G2 cross-retriever -> F5 latency -> D1 training.
set -uo pipefail
ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
PY2=/home/ubuntu/miniconda3/envs/verl2/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal:${PYTHONPATH:-}"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
LOG=$ROOT/logs/rebuttal; S=$LOG/status_after_dumps.txt
mkdir -p "$LOG"; cd "$ROOT"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

note "=== after-dumps queue start (pid $$) ==="
while :; do
  n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true)
  d=$(ps -eo cmd --no-headers | grep -c "[d]ump_artifacts.py" || true)
  c=$(ps -eo cmd --no-headers | grep -c "[c]hain_dump_all.sh" || true)
  [[ "$n" -eq 0 && "$d" -eq 0 && "$c" -eq 0 ]] && break
  sleep 60
done
note "dumps finished, GPUs free"

# ---- B3: one generated query, m retriever instructions (embedding service only) ------------
for t in amazon mind esci; do
  if [[ -s "$ROOT/results/rebuttal/raw/${t}__b3_instr.jsonl" ]]; then note "SKIP b3/$t"; continue; fi
  note "B3 $t"
  HF_HUB_OFFLINE=1 "$PY2" scripts/rebuttal/b3_instruction_variants.py --task "$t" \
      >"$LOG/b3_$t.log" 2>&1
  note "  rc=$? | $(tail -1 "$LOG/b3_$t.log" | cut -c1-140)"
done

# ---- G2: cross-retriever on Beauty (bge-base, e5-large) ------------------------------------
note "G2 cross-retriever"
HF_HUB_OFFLINE=0 "$PY2" scripts/rebuttal/g2_cross_retriever.py --task amazon \
    >"$LOG/g2.log" 2>&1
note "  rc=$? | $(grep -E 'NDCG@10 macro' "$LOG/g2.log" | tr '\n' ' ' | cut -c1-260)"

# ---- F5: single-request latency -------------------------------------------------------------
note "F5 latency (beauty)"
HF_HUB_OFFLINE=1 "$PY" scripts/rebuttal/f5_latency.py --task amazon --n 48 \
   --intentq "$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf" \
   --single  "$ROOT/checkpoints/amazon_single_query_multi_400step/global_step_240/actor/merged_hf" \
   >"$LOG/f5_amazon.log" 2>&1
note "  rc=$? | $(grep -E 'total P50' "$LOG/f5_amazon.log" | tr '\n' ' ' | cut -c1-200)"

# ---- ESCI on its whole 2,723-query test split (settles the p=0.059 comparison) ---------------
note "ESCI full test split"
bash scripts/rebuttal/chain_dump_esci_full.sh
note "  rc=$?"

# ---- D1: the one training run of the night ---------------------------------------------------
note "handing off to D1"
bash scripts/rebuttal/chain_train_d1.sh
note "=== after-dumps queue done ==="
