#!/usr/bin/env bash
# ESCI on all 2,723 test queries instead of the published 400-query sample.
#
# The published sample leaves the load-bearing ESCI comparison — INTENT-Q + fusion vs the raw
# search query — at +0.0032, p = 0.059. That is the one conclusion in the whole set that more data
# can actually settle, and ESCI prompts are short enough that the whole test split costs minutes.
# The spec makes the same point: on this task, more queries beats more seeds.
set -uo pipefail
ROOT=/home/ubuntu/Project
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
LOG=$ROOT/logs/rebuttal; RAW=$ROOT/results/rebuttal/raw; S=$LOG/status_esci_full.txt
mkdir -p "$LOG" "$RAW"; cd "$ROOT"
note(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$S"; }

CK=$ROOT/checkpoints
BASE="Qwen/Qwen3-4B-Instruct-2507"

run(){ local arm=$1 mode=$2 ckpt=$3; shift 3
  local out="$RAW/esci_full__${arm}"
  if [[ -s "$out.jsonl" ]]; then note "SKIP $arm"; return; fi
  note "DUMP esci_full/$arm mode=$mode"
  "$PY" scripts/rebuttal/dump_artifacts.py --task esci_full --arm "$arm" --mode "$mode" \
      --checkpoint "$ckpt" --out "$out" --gpu-mem 0.35 "$@" >"$LOG/dump_esci_full_${arm}.log" 2>&1
  note "  rc=$? | $(grep -E 'MACRO|parse rate' "$LOG/dump_esci_full_${arm}.log" | tr '\n' ' ' | cut -c1-180)"
}

note "=== esci_full dump start (pid $$) ==="
while :; do
  n=$(ps -eo cmd --no-headers | grep -c "[m]ain_ppo" || true)
  d=$(ps -eo cmd --no-headers | grep -c "[d]ump_artifacts.py" || true)
  c=$(ps -eo cmd --no-headers | grep -c "[c]hain_dump_all.sh" || true)
  g=$(ps -eo cmd --no-headers | grep -c "[g]2_cross_retriever.py" || true)
  f=$(ps -eo cmd --no-headers | grep -c "[f]5_latency.py" || true)
  [[ "$n" -eq 0 && "$d" -eq 0 && "$c" -eq 0 && "$g" -eq 0 && "$f" -eq 0 ]] && break
  sleep 60
done
note "GPUs free"

# Retry of the one arm that failed in the main chain: Beauty G4's multi-aspect descriptions can
# exceed the embedding service's 512-token window, which answers HTTP 400 rather than truncating.
# `common.fit_to_embedder` now word-trims only the strings that would overflow, so every arm that
# already embedded cleanly is unchanged. Generation succeeded first time (2014/2039 complete
# lists); only the embedding step needs redoing.
if [[ ! -s "$RAW/amazon__g4_decompose.jsonl" ]]; then
  note "RETRY amazon/g4_decompose (embedder 512-token overflow, now fixed)"
  "$PY" scripts/rebuttal/dump_artifacts.py --task amazon --arm g4_decompose --mode decompose \
      --checkpoint "$BASE" --out "$RAW/amazon__g4_decompose" --gpu-mem 0.35 --max-tokens 768 \
      >"$LOG/dump_amazon_g4_decompose.log" 2>&1
  note "  rc=$? | $(grep -E 'complete lists' "$LOG/dump_amazon_g4_decompose.log" | tr '\n' ' ' | cut -c1-140)"
fi

# G2 died on a dtype mismatch (float16 queries against a float32 catalogue) after encoding all
# 43,982 documents. Fixed; retried here rather than lost.
if [[ ! -s "$ROOT/results/rebuttal/G2_cross_retriever/table.csv" ]]; then
  note "RETRY G2 cross-retriever"
  HF_HUB_OFFLINE=0 /home/ubuntu/miniconda3/envs/verl2/bin/python \
      scripts/rebuttal/g2_cross_retriever.py --task amazon >"$LOG/g2.log" 2>&1
  note "  rc=$? | $(grep -E 'NDCG@10 macro' "$LOG/g2.log" | tr '\n' ' ' | cut -c1-240)"
fi

run intentq        perintent   "$CK/esci_multi_intent_400step/global_step_400/actor/merged_hf"
run raw            raw         "$BASE"
run single_trained singlemulti "$CK/esci_single_query_400step/global_step_400/actor/merged_hf"
run base_perintent perintent   "$BASE"
run base_single    singlemulti "$BASE"

note "=== esci_full dump done ==="
