#!/usr/bin/env bash
# Re-dump the Beauty trained single-query baseline from a checkpoint known to be healthy.
#
# The published amazon__single_trained dump scores hit@10 0.0215 — half the *untrained* base
# model's 0.0439 — which cannot be right for a trained policy. Two candidate causes were checked
# and one was ruled out: the dump prompt is byte-identical to the training prompt, so it is not a
# prompt mismatch. What remains is the checkpoint. This run collapsed the same way the MultiQuery
# arm did: response_length/clip_ratio 0.008 through step 280, then 0.19 -> 0.83 by step 320, with
# training score falling 0.27 -> 0.043. The sibling dump amazon__single_trained_s400 (step 400) is
# 100% truncated, confirming it. Training score peaks at step 230, so 220 and 240 are the healthy
# checkpoints either side of the peak; both are dumped here so the arm is read off its real
# behaviour rather than off a collapsed policy.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
EXP=amazon_single_query_multi_400step
LOGD="$ROOT/logs/mq_eval"; mkdir -p "$LOGD"
say(){ echo "[sq-redump $(date '+%m-%d %H:%M:%S')] $*"; }

# Also wait out the 1536 eval chain as a whole: its merge phase holds no GPU and runs no dump, so
# polling only for those two would let this slip into that window and collide with its dumps.
while pgrep -f "[m]ain_ppo" >/dev/null || pgrep -f "[d]ump_artifacts.py" >/dev/null \
      || pgrep -f "[c]hain_multiquery_b1536_eval" >/dev/null; do
  say "waiting for the GPUs to clear"; sleep 120
done
curl -s -m 5 http://127.0.0.1:8001/v1/models >/dev/null || { say "embedding server is down"; exit 1; }

for STEP in 220 240; do
  CK="$ROOT/checkpoints/$EXP/global_step_$STEP/actor/merged_hf"
  if [ ! -d "$CK" ]; then
    say "merging step $STEP"
    CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
      --local_dir "$ROOT/checkpoints/$EXP/global_step_$STEP/actor" \
      --target_dir "$CK" >> "$LOGD/merge_sq_$STEP.log" 2>&1 || { say "MERGE FAILED $STEP"; continue; }
  fi
  say "dumping single_trained @ step $STEP"
  CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/dump_artifacts.py --task amazon \
    --arm single_trained_s$STEP --mode singlemulti --checkpoint "$CK" \
    --out "results/rebuttal/raw/amazon__single_trained_s$STEP" --gpu-mem 0.35 \
    > "$LOGD/dump_sq_$STEP.log" 2>&1
  say "step $STEP done"
done

say "comparing against the published dump and the untrained base"
$PY - <<'PYIN' 2>&1 | tee "$LOGD/single_trained_compare.log"
import json
for arm in ('single_trained','single_trained_s220','single_trained_s240','base_single'):
    try: rows=[json.loads(l) for l in open(f'results/rebuttal/raw/amazon__{arm}.jsonl')]
    except FileNotFoundError: print(f"{arm:24s} 缺失"); continue
    n=len(rows)
    ranks=[r['target_global_ranks'][0] for r in rows if r.get('target_global_ranks')]
    med=sorted(ranks)[len(ranks)//2] if ranks else 0
    print(f"{arm:24s} n={n:5d} parsed={sum(r.get('parsed',False) for r in rows)/n:.3f} "
          f"trunc={sum(r.get('truncated',False) for r in rows)/n:.3f} "
          f"hit@10={sum(1 for x in ranks if 0<x<=10)/n:.4f} "
          f"hit@100={sum(1 for x in ranks if 0<x<=100)/n:.4f} rank中位={med}")
PYIN
say "ALL DONE"
