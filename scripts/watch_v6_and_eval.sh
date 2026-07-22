#!/usr/bin/env bash
# Wait for v5 training to finish, then merge the val-peak + final checkpoints and run
# the 512/intent balanced test-set eval. Runs unattended overnight.
set -uo pipefail
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="/home/ubuntu/Project/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export MIND_EMBEDDING_URL="http://127.0.0.1:8001"
export MIND_NEWS_EMBEDDING_CACHE="/home/ubuntu/Project/data/processed/mind_qwen3_embedding_4b"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN

EXP=mind_candidate_aware_intent_next1_v6_aucreward_400step
CKDIR=checkpoints/$EXP
FILELOG=logs/grpo_mind_candidate_aware/file/$EXP.jsonl
TEST='data/processed/mind_candidate_aware_intent_next1_session_v5/test-*.parquet'
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python

echo "[watch] waiting for v5 training to finish..."
# wait until the main_ppo process for v5 is gone AND step 400 checkpoint exists
while true; do
  running=$(ps aux | grep 'main_ppo' | grep -v grep | wc -l)
  have400=$([ -d "$CKDIR/global_step_400" ] && echo 1 || echo 0)
  if [ "$running" -eq 0 ] && [ "$have400" -eq 1 ]; then break; fi
  # also break if process gone and at least step 380 saved (in case it stops at 399)
  if [ "$running" -eq 0 ] && [ -d "$CKDIR/global_step_380" ]; then break; fi
  sleep 120
done
echo "[watch] training done. picking val-peak checkpoint..."

# find val-peak step (macro ndcg) among SAVED checkpoints (multiples of 20)
PEAK=$($PY - <<PYEOF
import json,glob,os
intents=['personalized','exploratory','trending','zeitgeist']
best=(0,-1)
saved=set()
for d in glob.glob("$CKDIR/global_step_*"):
    try: saved.add(int(d.split('_')[-1]))
    except: pass
for line in open("$FILELOG"):
    d=json.loads(line); dd=d.get('data',{})
    if 'val-core/mind_candidate_aware_personalized/reward/mean@1' not in dd: continue
    st=d['step']
    if st not in saved: continue
    m=sum(dd[f'val-aux/mind_candidate_aware_{i}/ndcg_{i}/mean@1'] for i in intents)/4
    if m>best[0]: best=(m,st)
print(best[1] if best[1]>0 else 400)
PYEOF
)
echo "[watch] val-peak saved checkpoint: step $PEAK"

for STEP in $PEAK 400; do
  CK=$CKDIR/global_step_$STEP/actor
  [ -d "$CK" ] || { echo "[watch] no step $STEP, skip"; continue; }
  if ! ls $CK/merged_hf/*.safetensors >/dev/null 2>&1; then
    echo "[watch] merging step $STEP..."
    CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
      --local_dir "$CK" --target_dir "$CK/merged_hf" >> logs/watch_v6_merge.log 2>&1
  fi
  echo "[watch] test-eval step $STEP..."
  $PY scripts/eval_candidate_aware_testset.py \
    --checkpoint "$CK/merged_hf" --test-glob "$TEST" --per-intent 512 --gpu-mem 0.35 \
    --label "v6-step$STEP" --out "reports/testset_v6_step$STEP.md" >> logs/watch_v6_eval.log 2>&1
  echo "[watch] done step $STEP -> reports/testset_v6_step$STEP.md"
done
echo "[watch] ALL DONE"
