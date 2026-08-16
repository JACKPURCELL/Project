#!/usr/bin/env bash
# Decide from the Steam transfer probe whether training Steam is worth 6 hours, then act.
#
# The rule is written down here rather than left to judgement after the fact, so the decision can
# be checked against what was actually measured:
#
#   TRAIN if either signal is alive
#     (a) decomposition under the transferred policy is positive with p < 0.05 — the margin the
#         method is about already exists, and training amplified it on every category so far; or
#     (b) transfer of training is positive with p < 0.05 — the policy's learned behaviour is useful
#         on this data even if the decomposition margin has not appeared yet. Video Games is the
#         precedent: its transferred decomposition margin was +0.0002 (p=0.91), and training on the
#         category still produced +0.0038 (p=0.024).
#   SKIP if both are dead. Steam documents are 206 characters against Beauty's 1,102 and carry no
#     description, so the lanes would have nothing distinct to match against. Training changes the
#     generation side; it cannot put information into the documents.
#
# A skip is written up as a result, not silently dropped — the condition it demonstrates ("the
# method needs document text rich enough to carry several facets") is worth stating.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
PY2=/home/ubuntu/miniconda3/envs/verl2/bin/python
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
BEAUTY="$ROOT/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf"
NOTE="$ROOT/results/rebuttal/STEAM_DECISION.md"
say(){ echo "[st-dec $(date +%H:%M:%S)] $*"; }

say "waiting for the Steam transfer probe..."
while pgrep -f "chain_steam.sh" >/dev/null || pgrep -f "category_transfer_eval" >/dev/null; do
  sleep 120
done
[ -f "$ROOT/results/rebuttal/CATEGORY_TRANSFER_st.md" ] || { say "no transfer report; abort"; exit 1; }

DECISION=$($PY2 - <<'EOF'
import json, re
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/home/ubuntu/Project/results/rebuttal")
def boot(x, y):
    fx, fy = R/f"transfer_st__{x}_rows.parquet", R/f"transfer_st__{y}_rows.parquet"
    if not (fx.exists() and fy.exists()):
        return None
    A = pd.read_parquet(fx).groupby("key")["ndcg10"].mean()
    B = pd.read_parquet(fy).groupby("key")["ndcg10"].mean()
    c = A.index.intersection(B.index)
    if len(c) < 50:
        return None
    d = (A.loc[c] - B.loc[c]).to_numpy()
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(1)
    return float(d.mean()), 2 * min((bs <= 0).mean(), (bs >= 0).mean())
dec = boot("beautytrained_perintent", "beautytrained_single")
tra = boot("beautytrained_perintent", "base_perintent")
ok = ((dec and dec[0] > 0 and dec[1] < 0.05) or (tra and tra[0] > 0 and tra[1] < 0.05))
print("TRAIN" if ok else "SKIP")
Path("/tmp/steam_decision.json").write_text(json.dumps(
    {"decomposition": dec, "transfer": tra, "decision": "TRAIN" if ok else "SKIP"}))
EOF
)
say "decision: $DECISION"
D=$(cat /tmp/steam_decision.json)

if [ "$DECISION" != "TRAIN" ]; then
  {
    echo "# Steam: measured, not trained"
    echo
    echo "Transfer probe run; training deliberately skipped. Numbers behind the decision:"
    echo
    echo '```'; echo "$D"; echo '```'
    echo
    echo "Both signals were dead: neither the decomposition margin under the transferred policy nor"
    echo "the transfer of training itself was positive and significant. Steam's documents average"
    echo "206 characters (title, tags, publisher, platform) against Beauty's 1,102, and carry no"
    echo "product description — the lanes generate different facets to match against document text,"
    echo "and here there is no such text to match. Training optimises the generation side and cannot"
    echo "add information to the documents, so 6 GPU-hours would not have changed this."
    echo
    echo "This is a usable result: it bounds the method to settings whose item documents are rich"
    echo "enough to carry several facets, and it is measured rather than asserted."
  } > "$NOTE"
  say "wrote $NOTE"
  exit 0
fi

# ---- balanced training set, same size as every other category ---------------
if [ ! -f data/processed/st_multi_intent_balanced_400/train-00000.parquet ]; then
  say "balanced training set"
  PYTHONPATH=src $PY2 - <<'EOF' || exit 1
import glob, numpy as np, pandas as pd
from pathlib import Path
SRC="data/processed/st_multi_intent"; OUT=Path("data/processed/st_multi_intent_balanced_400")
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

say "training"
mkdir -p logs/grpo_st/stdout
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
DATA_DIR=$ROOT/data/processed/st_multi_intent_balanced_400 \
AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/st_qwen3_embedding_4b \
CKPT=$ROOT/checkpoints/st_multi_intent_400step \
EXPERIMENT_NAME=st_multi_intent_400step \
LOG_DIR=$ROOT/logs/grpo_st \
TOTAL_TRAINING_STEPS=400 SAVE_FREQ=50 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_st \
bash scripts/run_amazon_multi_intent_grpo.sh trainer.max_actor_ckpt_to_keep=2 \
  > logs/grpo_st/stdout/st_400step.log 2>&1
say "training exited"

STEP=$(cat "$ROOT/checkpoints/st_multi_intent_400step/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
if [ "${STEP:-0}" -ge 350 ]; then
  MERGED="$ROOT/checkpoints/st_multi_intent_merged_step$STEP"
  [ -d "$MERGED" ] || CUDA_VISIBLE_DEVICES="" $PY -m verl.model_merger merge --backend fsdp \
    --local_dir "$ROOT/checkpoints/st_multi_intent_400step/global_step_$STEP/actor" \
    --target_dir "$MERGED"
  for a in perintent single; do
    CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_eval.py --prefix st \
      --arm $a --checkpoint "$MERGED" --label "sttrained_$a" --n-per-intent 512 || say "$a FAILED"
  done
  CUDA_VISIBLE_DEVICES=7 $PY scripts/rebuttal/category_transfer_report.py --prefix st || true
else
  say "training only reached step ${STEP:-0}; skipping trained arms"
fi
say "ALL DONE"
