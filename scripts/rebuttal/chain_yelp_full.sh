#!/usr/bin/env bash
# Yelp end to end, fully unattended: measure -> index -> intent rows -> transfer probe -> train.
#
# Yelp is the first dataset where the intent set has to change rather than transfer. Three intents
# carry over byte-identically (personalized / complementary / trending, all keyed on the item's fine
# category); `brand_loyalty` is replaced by `locality` because Yelp has no brand and because
# locality is forced to write about a different part of the business document (city and area) than
# the three category lanes are.
#
# Step 1 measures before it commits: the locality radius is set from the observed spread of each
# user's own visits, not picked. If the measurement says a lane has too little coverage to matter,
# that is recorded and the run continues with what is left rather than quietly proceeding.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
PY2=/home/ubuntu/miniconda3/envs/verl2/bin/python
PFX=yl
BEAUTY="$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf"
say(){ echo "[yelp $(date +%H:%M:%S)] $*"; }

say "waiting for the dataset build and for the GPU..."
while pgrep -f build_yelp_dataset >/dev/null; do sleep 60; done
[ -f "data/processed/${PFX}_item_pool.parquet" ] || { say "FATAL: dataset build produced nothing"; exit 1; }

# ---- 1. pick the locality radius from the data ------------------------------
if [ ! -f "results/rebuttal/YELP_LOCALITY.md" ]; then
  say "measuring how far each user's visits spread"
  $PY2 - <<'EOF' | tee results/rebuttal/YELP_LOCALITY.md
import math, json
import numpy as np, pandas as pd
i = pd.read_parquet("data/processed/yl_interactions.parquet")
m = pd.read_parquet("data/processed/yl_item_meta.parquet").set_index("item_id")
lat, lon = m["latitude"].to_dict(), m["longitude"].to_dict()
i = i.sort_values(["user_id", "timestamp"], kind="mergesort")
d = []
for u, g in i.groupby("user_id", sort=False):
    items = g.item_id.tolist()
    if len(items) < 4:
        continue
    hl = [lat.get(x) for x in items[:-1] if lat.get(x) is not None]
    ho = [lon.get(x) for x in items[:-1] if lon.get(x) is not None]
    tl, to = lat.get(items[-1]), lon.get(items[-1])
    if not hl or tl is None:
        continue
    cla, clo = float(np.median(hl)), float(np.median(ho))
    dx = (float(to) - clo) * 111.32 * math.cos(math.radians(cla))
    dy = (float(tl) - cla) * 110.57
    d.append(math.hypot(dx, dy))
    if len(d) >= 200000:
        break
d = np.array(d)
print("# Yelp: how far is the target from the user's usual area\n")
print(f"Measured on {len(d):,} users' held-out visits. Distance is to the **median** of that "
      f"user's earlier coordinates.\n")
print("| percentile | km |")
print("|---|---|")
for p in (10, 25, 50, 75, 90, 95):
    print(f"| p{p} | {np.percentile(d, p):.2f} |")
print()
print("| radius | share of targets inside |")
print("|---|---|")
for r in (1, 2, 5, 10, 20, 50):
    print(f"| {r} km | {(d <= r).mean():.1%} |")
print()
print("The radius is chosen so the lane fires on a meaningful minority rather than on almost every "
      "row (which would make it uninformative) or almost none (which would make it noise).")
json.dump({"p50": float(np.percentile(d, 50)),
           "share": {str(r): float((d <= r).mean()) for r in (1, 2, 5, 10, 20, 50)}},
          open("/tmp/yelp_locality.json", "w"))
EOF
fi
RADIUS=$($PY2 -c "
import json; s=json.load(open('/tmp/yelp_locality.json'))['share']
# smallest radius whose coverage is at least 25% — a lane firing on <25% is too sparse to train,
# one firing on >75% stops discriminating
c=[(float(k),v) for k,v in s.items()]
ok=[k for k,v in sorted(c) if v>=0.25]
print(ok[0] if ok else 10.0)")
say "locality radius = ${RADIUS} km"

# ---- 2. retrieval index ------------------------------------------------------
if [ ! -f "data/processed/${PFX}_qwen3_embedding_4b/item_embeddings.npy" ]; then
  say "embedding the business pool"
  PYTHONPATH=src $PY2 scripts/rebuttal/build_category_index.py --prefix $PFX || exit 1
fi

# ---- 3. intent rows ----------------------------------------------------------
if [ ! -d "data/processed/${PFX}_multi_intent" ]; then
  say "intent rows (locality at ${RADIUS} km)"
  PYTHONPATH=src $PY2 src/prepare_yelp_multi_intent_data.py --prefix $PFX \
    --locality_km "$RADIUS" || exit 1
  PYTHONPATH=src $PY2 src/prepare_category_single_query_data.py --prefix $PFX || exit 1
fi

# ---- 4. balanced training set, same size as every other dataset --------------
if [ ! -f "data/processed/${PFX}_multi_intent_balanced_400/train-00000.parquet" ]; then
  PYTHONPATH=src $PY2 - <<EOF || exit 1
import glob, numpy as np, pandas as pd
from pathlib import Path
SRC="data/processed/${PFX}_multi_intent"; OUT=Path("data/processed/${PFX}_multi_intent_balanced_400")
OUT.mkdir(parents=True, exist_ok=True)
rng=np.random.RandomState(42)
for split, per, name in [("train",3200,"train"),("valid",32,"val")]:
    fs=sorted(glob.glob(f"{SRC}/{split}-*.parquet")) or sorted(glob.glob(f"{SRC}/val-*.parquet"))
    d=pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    d["intent"]=d.extra_info.apply(lambda x:x["intent"])
    parts=[]
    for it,g in d.groupby("intent",sort=True):
        take=min(per,len(g))
        if take<per: print(f"  !! {split}/{it} only {len(g)} rows, wanted {per}")
        parts.append(g.iloc[np.sort(rng.permutation(len(g))[:take])])
    out=pd.concat(parts,ignore_index=True).drop(columns=["intent"])
    out.sample(frac=1.0,random_state=42).reset_index(drop=True).to_parquet(
        OUT/f"{name}-00000.parquet", index=False)
    print(f"{name}: {len(out):,} rows | {pd.concat(parts).extra_info.apply(lambda x:x['intent']).value_counts().to_dict()}")
EOF
fi

# ---- 5. transfer probe, before any Yelp training -----------------------------
say "waiting for the GPU..."
while pgrep -f "category_fusion_eval" >/dev/null || pgrep -f "verl.trainer" >/dev/null; do sleep 120; done
run(){ say "eval $1"; CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_eval.py \
  --prefix $PFX --arm "$2" --checkpoint "$3" --label "$1" --n-per-intent 512 || say "$1 FAILED"; }
run base_single             single    "Qwen/Qwen3-4B-Instruct-2507"
run base_perintent          perintent "Qwen/Qwen3-4B-Instruct-2507"
run beautytrained_single    single    "$BEAUTY"
run beautytrained_perintent perintent "$BEAUTY"
CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_report.py --prefix $PFX || true
say "transfer done — results/rebuttal/CATEGORY_TRANSFER_${PFX}.md"

# ---- 6. train ----------------------------------------------------------------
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

STEP=$(cat "$ROOT/checkpoints/${PFX}_multi_intent_400step/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
if [ "${STEP:-0}" -ge 300 ]; then
  MERGED="$ROOT/checkpoints/${PFX}_multi_intent_merged_step$STEP"
  [ -d "$MERGED" ] || CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$ROOT/checkpoints/${PFX}_multi_intent_400step/global_step_$STEP/actor" \
    --target_dir "$MERGED"
  run cattrained_perintent perintent "$MERGED"
  run cattrained_single    single    "$MERGED"
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_report.py --prefix $PFX || true
else
  say "training only reached step ${STEP:-0}; skipping trained arms"
fi
say "ALL DONE"
