#!/usr/bin/env bash
# Clothing end to end: dataset -> index -> intent rows -> transfer eval (C) -> training (A) -> report.
#
# Runs behind the Video Games work rather than beside it: both need GPU 7 for generation and both
# want the whole machine for training, so overlapping them would just make each slower and make a
# failure harder to attribute.
#
# Sports_and_Outdoors is the third category for the cross-category claim — 16.8M interactions and 617k items
# against Beauty's 4.8M/168k, and a brand-driven purchase pattern rather than Beauty's
# replenishment-driven one. The retrieval pool is still capped at Beauty's 43,982 so catalogue size
# does not become the explanation for whatever we see.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY2=/home/ubuntu/miniconda3/envs/verl2/bin/python
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
PFX=sp
BEAUTY="$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf"
say() { echo "[cl $(date +%H:%M:%S)] $*"; }

# ---- wait for everything Video Games is doing -------------------------------
say "waiting for any other category work and for the download..."
while pgrep -f "run_amazon_multi_intent_grpo" >/dev/null \
   || pgrep -f "category_transfer_eval" >/dev/null \
   || pgrep -f "chain_clothing_full" >/dev/null \
   || ! grep -q "SPORTS DOWNLOAD DONE" logs/c4/dl_sports.log 2>/dev/null; do sleep 60; done
say "GPU free"

# ---- 1. dataset -------------------------------------------------------------
if [ ! -f "data/processed/${PFX}_item_pool.parquet" ]; then
  say "building dataset (16.8M interactions, 18GB metadata — this is the slow step)"
  PYTHONPATH=src $PY2 src/build_category_dataset.py \
    --category Sports_and_Outdoors --prefix $PFX || { say "dataset FAILED"; exit 1; }
fi

# ---- 2. retrieval index -----------------------------------------------------
if [ ! -f "data/processed/${PFX}_qwen3_embedding_4b/item_embeddings.npy" ]; then
  say "embedding the pool"
  PYTHONPATH=src $PY2 scripts/rebuttal/build_category_index.py --prefix $PFX \
    || { say "index FAILED"; exit 1; }
fi

# ---- 3. intent-labelled rows ------------------------------------------------
if [ ! -d "data/processed/${PFX}_multi_intent" ]; then
  say "intent rows"
  PYTHONPATH=src $PY2 src/prepare_category_multi_intent_data.py --prefix $PFX || exit 1
  PYTHONPATH=src $PY2 src/prepare_category_single_query_data.py --prefix $PFX || exit 1
fi

# ---- 4. balanced training set, same size as Beauty's ------------------------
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

# ---- 5. transfer eval, before any Clothing training -------------------------
run() { say "eval $1"; CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_eval.py \
    --prefix $PFX --arm "$2" --checkpoint "$3" --label "$1" --n-per-intent 512 || say "$1 FAILED"; }
run base_perintent          perintent "Qwen/Qwen3-4B-Instruct-2507"
run base_single             single    "Qwen/Qwen3-4B-Instruct-2507"
run beautytrained_perintent perintent "$BEAUTY"
run beautytrained_single    single    "$BEAUTY"
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_report.py --prefix $PFX || true
say "transfer (test C) done — report at results/rebuttal/CATEGORY_TRANSFER_${PFX}.md"

# ---- 6. train on Clothing, same recipe as Beauty and Video Games ------------
say "training"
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

# ---- 7. category-trained arms + final report --------------------------------
STEP=$(cat "$ROOT/checkpoints/${PFX}_multi_intent_400step/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
if [ "${STEP:-0}" -ge 350 ]; then
  MERGED="$ROOT/checkpoints/${PFX}_multi_intent_merged_step$STEP"
  [ -d "$MERGED" ] || CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$ROOT/checkpoints/${PFX}_multi_intent_400step/global_step_$STEP/actor" \
    --target_dir "$MERGED"
  run sptrained_perintent perintent "$MERGED"
  run sptrained_single    single    "$MERGED"
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_report.py --prefix $PFX || true
else
  say "training only reached step ${STEP:-0}; skipping the trained arms"
fi
say "ALL DONE"
