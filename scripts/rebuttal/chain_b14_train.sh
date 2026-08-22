#!/usr/bin/env bash
# In-domain GRPO on the 2014 Beauty build (prefix b14), then the same two evaluation scopes again.
#
# Why: the zero-retraining numbers on b14 put us at R@5 = 0.0239 on GLoSS's own scope against their
# 0.0681, and the decomposition margin came out at zero there (+0.0017 rule-firing, -0.0010 on all
# targets). Both of those are confounded by the same thing: the policy applied to b14 was trained on
# the *2023* Beauty catalogue, so it has never seen this item universe or these shorter documents
# (569 characters here against 1,102 in 2023). This run removes that confound, and it is the only
# version of the comparison that is fair to either side.
#
# The recipe is byte-identical to the Beauty / Video Games / Clothing / Sports runs: 400 steps,
# batch 32, rollout.n 4, 0.6*NDCG@500 + 0.4*AUC + format, balanced training set of 3,200 rows per
# intent. Only the data directory and the embedding cache change. In particular `rank_topk` stays at
# 500 even though this catalogue is 12,094 rather than 43,982, because changing it would make this
# the one category trained under a different reward.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY2=/home/ubuntu/miniconda3/envs/verl2/bin/python
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
PFX=b14
FUSIONS=zmax,rrf60,rrf10,interleave,budget_split
LOGD="$ROOT/logs/b14"; mkdir -p "$LOGD"
say(){ echo "[b14-train $(date +%H:%M:%S)] $*"; }

say "waiting for the GPU..."
while pgrep -f "category_fusion_eval" >/dev/null || pgrep -f "category_transfer_eval" >/dev/null \
   || pgrep -f "verl.trainer" >/dev/null; do sleep 60; done

# ---- 1. balanced training set, same construction as every other category ----
if [ ! -f "data/processed/${PFX}_multi_intent_balanced_400/train-00000.parquet" ]; then
  say "balanced training set"
  PYTHONPATH=src $PY2 - <<EOF || exit 1
import glob, numpy as np, pandas as pd
from pathlib import Path
SRC="data/processed/${PFX}_multi_intent"; OUT=Path("data/processed/${PFX}_multi_intent_balanced_400")
OUT.mkdir(parents=True, exist_ok=True)
rng=np.random.RandomState(42)
for split, per, name in [("train",3200,"train"),("valid",32,"val")]:
    d=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{SRC}/{split}-*.parquet"))],
                ignore_index=True)
    d["intent"]=d.extra_info.apply(lambda x:x["intent"])
    parts=[]
    for it,g in d.groupby("intent",sort=True):
        take=min(per,len(g))
        if take<per: print(f"  !! {split}/{it} only {len(g)} rows, wanted {per}")
        parts.append(g.iloc[np.sort(rng.permutation(len(g))[:take])])
    out=pd.concat(parts,ignore_index=True).drop(columns=["intent"])
    out.sample(frac=1.0,random_state=42).reset_index(drop=True).to_parquet(
        OUT/f"{name}-00000.parquet", index=False)
    print(f"{name}: {len(out):,} rows")
EOF
fi

# ---- 2. train ---------------------------------------------------------------
say "training 400 steps"
mkdir -p logs/grpo_${PFX}/stdout
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
DATA_DIR=$ROOT/data/processed/${PFX}_multi_intent_balanced_400 \
AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/${PFX}_qwen3_embedding_4b \
CKPT=$ROOT/checkpoints/${PFX}_multi_intent_400step \
EXPERIMENT_NAME=${PFX}_multi_intent_400step \
LOG_DIR=$ROOT/logs/grpo_${PFX} \
TOTAL_TRAINING_STEPS=400 SAVE_FREQ=50 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_${PFX} \
bash scripts/run_amazon_multi_intent_grpo.sh trainer.max_actor_ckpt_to_keep=2 \
  > logs/grpo_${PFX}/stdout/${PFX}_400step.log 2>&1
say "training exited"

# ---- 3. merge and re-evaluate both scopes -----------------------------------
STEP=$(cat "$ROOT/checkpoints/${PFX}_multi_intent_400step/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
say "latest checkpoint step ${STEP:-0}"
if [ "${STEP:-0}" -lt 350 ]; then
  say "training only reached step ${STEP:-0}; not evaluating a half-trained policy"
  exit 1
fi
MERGED="$ROOT/checkpoints/${PFX}_multi_intent_merged_step$STEP"
[ -d "$MERGED" ] || CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
  --local_dir "$ROOT/checkpoints/${PFX}_multi_intent_400step/global_step_$STEP/actor" \
  --target_dir "$MERGED" >> "$LOGD/merge.log" 2>&1

ti(){ say "$1"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix $PFX --arm "$2" --checkpoint "$MERGED" --label "$1" --n-per-intent 512 --gpu-mem 0.35 \
  > "$LOGD/$1.log" 2>&1 || say "$1 FAILED"; }
fu(){ say "fusion $2 ($1)"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_fusion_eval.py \
  --prefix "$1" --index-prefix $PFX --checkpoint "$MERGED" --label "$2" --n-rows 2048 --seed 0 \
  --gpu-mem 0.35 --fusion "$FUSIONS" > "$LOGD/$1_$2.log" 2>&1 || say "$2 FAILED"; }

ti b14_b14trained_perintent perintent 0 &
ti b14_b14trained_single    single    1 &
fu b14     b14trained_allfusion 2 &
fu b14_all b14trained_allfusion 3 &
wait
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_report.py --prefix $PFX \
  >> "$LOGD/report.log" 2>&1 || true
say "ALL DONE — fusion_b14{,_all}__b14trained_allfusion.json, transfer_b14__b14_b14trained_*.json"
