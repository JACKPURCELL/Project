#!/usr/bin/env bash
# One 2014 Amazon category end to end, matching what was done for Beauty (prefix b14).
#
#   CAT=Toys_and_Games PFX=t14 bash scripts/rebuttal/chain_amazon2014_category.sh
#
# Why these categories: GLoSS publishes Toys (R@5 0.0796 / N@5 0.0529) and Sports (0.0364 / 0.0238)
# alongside Beauty (0.0681 / 0.0442), all on this release with the full catalogue as the pool, so three
# datasets give a comparison that does not rest on one. The build is verified against their Table 4
# counts before anything is trained, the same way the Beauty build reproduced 22,363 / 12,094 / 198,371
# exactly once untitled items were dropped.
#
# Two retrieval indexes are built per category: full documents (what our prompt is written against) and
# titles only (GLoSS's document field). Both are needed because on Beauty that choice moved the naming
# arm by +0.0117 R@5, so it cannot be assumed either way.
#
# Stages are idempotent: each one is skipped if its output already exists, so the chain can be re-run
# after an interruption without redoing the expensive parts.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
CAT=${CAT:?set CAT, e.g. Toys_and_Games}
PFX=${PFX:?set PFX, e.g. t14}
DDIR=${DDIR:-$ROOT/data/amazon2014_$(echo "$CAT" | tr 'A-Z' 'a-z' | cut -d_ -f1)}
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
BASE=Qwen/Qwen3-4B-Instruct-2507
BEAUTY14=$(ls -d "$ROOT"/checkpoints/b14_multi_intent_merged_step* 2>/dev/null | tail -1)
LOGD=$ROOT/logs/$PFX; mkdir -p "$LOGD"
say(){ echo "[$PFX $(date +%H:%M:%S)] $*"; }

say "waiting for the data and the GPUs..."
while [ ! -s "$DDIR/meta_${CAT}.json.gz" ] || pgrep -f "gloss_ckpt_on_2023" >/dev/null \
   || pgrep -f "verl.trainer.main" >/dev/null; do sleep 60; done
sleep 30   # let curl finish flushing the metadata file

# ---- 1. dataset -------------------------------------------------------------
if [ ! -f "data/processed/${PFX}_item_pool.parquet" ]; then
  say "building dataset from the 5-core files"
  $PY src/build_amazon2014_dataset.py --category "$CAT" --prefix "$PFX" --data-dir "$DDIR" \
    > "$LOGD/build.log" 2>&1 || { say "build FAILED, see $LOGD/build.log"; exit 1; }
fi
$PY -c "
import json; s=json.load(open('data/processed/${PFX}_stats.json'))
print('users %(users)s | items %(items_interacted)s | interactions %(interactions)s | mean seq %(mean_sequence_length)s | doc chars %(doc_chars_mean).0f' % s)"

# ---- 2. two indexes ---------------------------------------------------------
if [ ! -f "data/processed/${PFX}_qwen3_embedding_4b/item_embeddings.npy" ]; then
  say "index over full documents"
  $PY scripts/rebuttal/build_category_index.py --prefix "$PFX" > "$LOGD/index.log" 2>&1 \
    || { say "index FAILED"; exit 1; }
fi
if [ ! -f "data/processed/${PFX}title_qwen3_embedding_4b/item_embeddings.npy" ]; then
  say "index over titles only (GLoSS's document field)"
  $PY - <<EOF >> "$LOGD/index.log" 2>&1 || { say "title index FAILED"; exit 1; }
import numpy as np, pandas as pd, json, pathlib, sys
sys.path.insert(0,'src')
from amazon_qwen_embedding import EmbeddingClient
pool=pd.read_parquet('data/processed/${PFX}_item_pool.parquet')
docs=[f"Title: {t}" for t in pool['title'].astype(str)]
ids=pool['item_id'].astype(str).tolist()
cli=EmbeddingClient()
E=np.concatenate([np.asarray(cli.embed(docs[b:b+128]),dtype=np.float32) for b in range(0,len(docs),128)])
d=pathlib.Path('data/processed/${PFX}title_qwen3_embedding_4b'); d.mkdir(parents=True,exist_ok=True)
np.save(d/'item_embeddings.npy',E)
np.save(d/'item_ids.npy',np.asarray(ids,dtype=f'<U{max(len(i) for i in ids)}'))
(d/'meta.json').write_text(json.dumps({"documents":"Title: <title> only","n":len(ids),"dim":int(E.shape[1])}))
print("title index", E.shape)
EOF
fi
say "indexes ready"

# ---- 3. intent rows, both scopes -------------------------------------------
if [ ! -d "data/processed/${PFX}_multi_intent" ]; then
  say "intent rows (rule-firing scope)"
  $PY src/prepare_category_multi_intent_data.py --prefix "$PFX" >> "$LOGD/prep.log" 2>&1 || exit 1
  $PY src/prepare_category_single_query_data.py --prefix "$PFX" >> "$LOGD/prep.log" 2>&1 || exit 1
fi
if [ ! -d "data/processed/${PFX}_all_multi_intent" ]; then
  say "intent rows (all held-out purchases)"
  $PY src/prepare_category_multi_intent_data.py --prefix "$PFX" --all-targets \
     --out_dir "data/processed/${PFX}_all_multi_intent" >> "$LOGD/prep.log" 2>&1 || exit 1
  $PY src/prepare_category_single_query_data.py --prefix "$PFX" --all-targets \
     --out_dir "data/processed/${PFX}_all_single_query" >> "$LOGD/prep.log" 2>&1 || exit 1
fi

# ---- 4. balanced training slice, same construction as every other run -------
if [ ! -f "data/processed/${PFX}_multi_intent_balanced_400/train-00000.parquet" ]; then
  say "balanced training set"
  $PY - <<EOF || exit 1
import glob, numpy as np, pandas as pd
from pathlib import Path
SRC="data/processed/${PFX}_multi_intent"; OUT=Path("data/processed/${PFX}_multi_intent_balanced_400")
OUT.mkdir(parents=True, exist_ok=True)
rng=np.random.RandomState(42)
for split, per, name in [("train",3200,"train"),("valid",32,"val")]:
    d=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{SRC}/{split}-*.parquet"))],ignore_index=True)
    d["intent"]=d.extra_info.apply(lambda x:x["intent"])
    parts=[]
    for it,g in d.groupby("intent",sort=True):
        take=min(per,len(g))
        if take<per: print(f"  !! {split}/{it} only {len(g)} rows, wanted {per}")
        parts.append(g.iloc[np.sort(rng.permutation(len(g))[:take])])
    o=pd.concat(parts,ignore_index=True).drop(columns=["intent"])
    o.sample(frac=1.0,random_state=42).reset_index(drop=True).to_parquet(OUT/f"{name}-00000.parquet",index=False)
    print(f"{name}: {len(o):,} rows")
EOF
fi

# ---- 5. pre-training arms: base and the Beauty-2014 policy transferred ------
ti(){ say "$1"; CUDA_VISIBLE_DEVICES=${3:-0} $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix "$PFX" --arm "$2" --checkpoint "$4" --label "$1" --n-per-intent 512 --gpu-mem 0.35 \
  > "$LOGD/$1.log" 2>&1 || say "$1 FAILED"; }
[ -f "results/rebuttal/transfer_${PFX}__${PFX}_base_perintent.json" ] || {
  ti ${PFX}_base_perintent        perintent 0 "$BASE" &
  ti ${PFX}_base_single           single    1 "$BASE" &
  [ -n "$BEAUTY14" ] && ti ${PFX}_b14transfer_perintent perintent 2 "$BEAUTY14" &
  [ -n "$BEAUTY14" ] && ti ${PFX}_b14transfer_single    single    3 "$BEAUTY14" &
  wait; }

# ---- 6. in-domain training --------------------------------------------------
# dataloader_num_workers is 2 rather than the default 8: these prompts are large and the 8-worker
# default has twice had a worker killed by the host OOM killer near the end of a run.
if [ ! -d "checkpoints/${PFX}_multi_intent_400step" ]; then
  say "training 400 steps"
  mkdir -p logs/grpo_${PFX}/stdout
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
  DATA_DIR=$ROOT/data/processed/${PFX}_multi_intent_balanced_400 \
  AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/${PFX}_qwen3_embedding_4b \
  CKPT=$ROOT/checkpoints/${PFX}_multi_intent_400step EXPERIMENT_NAME=${PFX}_multi_intent_400step \
  LOG_DIR=$ROOT/logs/grpo_${PFX} TOTAL_TRAINING_STEPS=400 SAVE_FREQ=50 \
  RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_${PFX} \
  bash scripts/run_amazon_multi_intent_grpo.sh trainer.max_actor_ckpt_to_keep=2 \
    data.dataloader_num_workers=2 > logs/grpo_${PFX}/stdout/run.log 2>&1
  say "training exited"
fi
STEP=$(cat "checkpoints/${PFX}_multi_intent_400step/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
say "latest checkpoint step ${STEP:-0}"
[ "${STEP:-0}" -lt 300 ] && { say "training reached only ${STEP:-0}; stopping before the trained arms"; exit 1; }
MERGED=$ROOT/checkpoints/${PFX}_multi_intent_merged_step$STEP
[ -d "$MERGED" ] || CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
  --local_dir "checkpoints/${PFX}_multi_intent_400step/global_step_$STEP/actor" \
  --target_dir "$MERGED" >> "$LOGD/merge.log" 2>&1

# ---- 7. trained arms + the label-free tables on both scopes -----------------
ti ${PFX}_trained_perintent perintent 0 "$MERGED" &
ti ${PFX}_trained_single    single    1 "$MERGED" &
wait
fu(){ say "fusion $2 ($1)"; CUDA_VISIBLE_DEVICES=$3 $PY scripts/rebuttal/category_fusion_eval.py \
  --prefix "$1" --index-prefix "$PFX" --checkpoint "$4" --label "$2" --n-rows 2048 --seed 0 \
  --gpu-mem 0.35 --fusion zmax,rrf60,rrf10,interleave,budget_split > "$LOGD/$1_$2.log" 2>&1 \
  || say "$2 FAILED"; }
fu ${PFX}     trained_allfusion 0 "$MERGED" &
fu ${PFX}_all trained_allfusion 1 "$MERGED" &
fu ${PFX}     base_allfusion    2 "$BASE" &
wait
say "ALL DONE"
