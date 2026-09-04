#!/usr/bin/env bash
# Score the arms on the test rows the published build drops: eligible targets where no rule fires.
#
# 57% of the test split is in this complement. Only the label-free fused protocol is defined here —
# there is no gold intent to route on — so every arm generates all four lanes and is scored on the
# fusion, exactly as the paper's label-free table does. INTENT-Q is out of distribution on these
# rows (it trained only on rule-firing ones); how far it falls is the measurement.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
CK=$ROOT/checkpoints; BASE="Qwen/Qwen3-4B-Instruct-2507"
LOGD="$ROOT/logs/nointent"; mkdir -p "$LOGD"
say(){ echo "[nointent $(date '+%m-%d %H:%M:%S')] $*"; }

while [ ! -f "$ROOT/data/processed/amazon_nointent/stats.json" ]; do
  say "waiting for the no-intent test set"; sleep 60
done
while pgrep -f "[m]ain_ppo" >/dev/null || pgrep -f "[d]ump_artifacts.py" >/dev/null; do
  say "waiting for the GPUs to clear"; sleep 120
done
curl -s -m 5 http://127.0.0.1:8001/v1/models >/dev/null || { say "embedding server is down"; exit 1; }
say "rows: $(cat "$ROOT/data/processed/amazon_nointent/stats.json" | tr -d '\n')"

dump(){ # name mode checkpoint [extra...]
  local arm=$1 mode=$2 ck=$3; shift 3
  if [ -f "results/rebuttal/raw/amazon_nointent__$arm.jsonl" ]; then say "$arm exists, skip"; return; fi
  say "dumping $arm ($mode)"
  CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/dump_artifacts.py --task amazon_nointent \
    --arm "$arm" --mode "$mode" --checkpoint "$ck" \
    --out "results/rebuttal/raw/amazon_nointent__$arm" --gpu-mem 0.35 "$@" \
    > "$LOGD/dump_$arm.log" 2>&1 || say "DUMP FAILED $arm"
}

dump concat         concat     "$BASE"
dump base_perintent perintent  "$BASE"
dump single_trained singlemulti "$CK/amazon_single_query_multi_400step/global_step_240/actor/merged_hf"
dump intentq        perintent  "$CK/amazon_multi_intent_400step/global_step_400/actor/merged_hf"
dump mqrl           multiquery "$CK/amazon_multiquery_1536_400step_merged_step400" --n-lanes 4

say "scoring (label-free fusion only)"
$PY scripts/rebuttal/nointent_score.py > "$LOGD/score.log" 2>&1 || say "scoring failed"
say "ALL DONE -> $LOGD/score.log"
