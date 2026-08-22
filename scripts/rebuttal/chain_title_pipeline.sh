#!/usr/bin/env bash
# The point-at pipeline, kept separate from the published one end to end: naming prompt, naming SFT
# target, title-only retrieval index, and GRPO on the retrieval reward over the same index.
#
# Nothing here edits a path that backs a published number. The parallel artefacts are:
#   prompt   src/title_lane_prompt.py                       (reuses the intent labels/objectives)
#   data     data/processed/b14_title_{sft_*,multi_intent,multi_intent_balanced_400}
#   index    data/processed/b14title_qwen3_embedding_4b     (documents are "Title: <title>")
#   ckpts    checkpoints/b14_title_{sft_lora,sft_merged,grpo_400step}
#
# Why the whole stack changes together: the SFT target is a catalogue title, so a prompt asking for an
# attribute description contradicts the supervision, and an index of full documents dilutes the title
# the policy is being trained to produce. RL then keeps the title form but optimises the target's rank
# rather than string equality, so the rollouts decide how literal to be - GLoSS never optimises that
# step, and on the 94.21% of users where its naming misses, its Recall@5 falls to 0.0113.
#
# The SFT budget is set against theirs, because the capability being copied is title memorisation and
# that is bought with optimisation steps: they run 22,363 examples x 10 epochs at effective batch 16,
# about 14,000 steps. A first attempt at 3 epochs / batch 128 was 365 steps, 38x short, and would have
# failed the gate for the wrong reason. Ours is 20,585 examples x 10 epochs at batch 32, about 6,400
# steps; the row count is capped by our own min_history=3 rule, which drops the 32% of users with
# exactly five interactions, and that rule is shared with every other dataset so it stays.
#
# Every stage is gated on a measurement so an unattended run cannot waste the night.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
PFX=${PFX:-b14}
PY2=/home/ubuntu/miniconda3/envs/verl2/bin
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
BASE=Qwen/Qwen3-4B-Instruct-2507
SFT_CKPT=$ROOT/checkpoints/${PFX}_title_sft_lora
MERGED=$ROOT/checkpoints/${PFX}_title_sft_merged
TITLE_INDEX=$ROOT/data/processed/${PFX}title_qwen3_embedding_4b
LOGD=$ROOT/logs/title_pipeline; mkdir -p "$LOGD"
say(){ echo "[titlepipe $(date +%H:%M:%S)] $*"; }
# The generation stages need verl_old's own bin on PATH (vLLM JIT-compiles extensions and shells out
# to `ninja`), and the two vLLM flags that keep it off the flashinfer sampler, which cannot build
# against this box's CUDA 13.3 nvcc. Omitting these is what broke chain_steam_fusion three times.
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN

[ -f "$TITLE_INDEX/item_embeddings.npy" ] || { say "no title-only index at $TITLE_INDEX"; exit 1; }
say "waiting for the GPUs..."
while pgrep -f "slate_budget_eval" >/dev/null || pgrep -f "trainer.sft_trainer" >/dev/null \
   || pgrep -f "verl.trainer.main" >/dev/null; do sleep 60; done

sft(){   # epochs  save_freq  train_file
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "$PY2"/torchrun --standalone --nnodes=1 --nproc_per_node=8 \
    -m verl.trainer.sft_trainer \
    data.train_files="$3" \
    data.val_files="$ROOT/data/processed/${PFX}_title_sft_val.parquet" \
    data.messages_key=messages \
    data.max_length=4096 data.truncation=left \
    data.train_batch_size=${SFT_BATCH:-32} data.micro_batch_size_per_gpu=2 \
    model.path=$BASE \
    model.lora_rank=16 model.lora_alpha=16 model.target_modules=all-linear \
    model.enable_gradient_checkpointing=true \
    engine.model_dtype=bfloat16 engine.dtype=bfloat16 \
    optim.lr=1e-4 optim.lr_scheduler_type=cosine optim.lr_warmup_steps_ratio=0.03 \
    trainer.total_epochs=$1 \
    trainer.project_name=title-pipeline trainer.experiment_name=${PFX}_title_lora_r16 \
    trainer.default_local_dir="$SFT_CKPT" \
    trainer.logger=['console'] trainer.save_freq=$2 trainer.test_freq=200 \
    trainer.n_gpus_per_node=8 trainer.nnodes=1 trainer.seed=42
}

# ---- 1. smoke ---------------------------------------------------------------
if [ ! -f "$LOGD/smoke_ok" ]; then
  say "smoke SFT (512 rows, 1 epoch)"
  $PY -c "
import pandas as pd
pd.read_parquet('$ROOT/data/processed/${PFX}_title_sft_train.parquet').head(512).to_parquet('$LOGD/smoke_train.parquet', index=False)
print('smoke slice written')" || exit 1
  sft 1 100000 "$LOGD/smoke_train.parquet" > "$LOGD/smoke.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && { say "smoke FAILED rc=$rc, see $LOGD/smoke.log"; exit 1; }
  say "smoke loss trace: $(grep -aoE 'train/loss:[0-9.]+' "$LOGD/smoke.log" | head -1) -> $(grep -aoE 'train/loss:[0-9.]+' "$LOGD/smoke.log" | tail -1)"
  touch "$LOGD/smoke_ok"; rm -rf "$SFT_CKPT"
fi

# ---- 2. SFT ----------------------------------------------------------------
if [ ! -d "$SFT_CKPT" ]; then
  say "SFT ${SFT_EPOCHS:-10} epochs on 20,585 rows, effective batch ${SFT_BATCH:-32}"
  sft ${SFT_EPOCHS:-10} 1000 "$ROOT/data/processed/${PFX}_title_sft_train.parquet" > "$LOGD/sft.log" 2>&1 \
    || { say "SFT FAILED, see $LOGD/sft.log"; exit 1; }
fi
LAST=$(ls -d "$SFT_CKPT"/global_step_* 2>/dev/null | sed 's/.*_//' | sort -n | tail -1)
LAST=${LAST:+$SFT_CKPT/global_step_$LAST}
say "SFT done: ${LAST:-none}"
[ -z "${LAST:-}" ] && { say "no SFT checkpoint; stopping"; exit 1; }

# ---- 3. merge --------------------------------------------------------------
if [ ! -d "$MERGED" ]; then
  say "merging LoRA"
  # verl's SFT trainer writes FSDP shards (model_world_size_8_rank_*.pt) plus a lora_train_meta.json,
  # not a PEFT adapter directory, so the merge goes through verl.model_merger exactly as it does for
  # GRPO actor checkpoints. The merger reads the LoRA rank/alpha from that meta file and folds the
  # adapter into the base weights.
  CUDA_VISIBLE_DEVICES="" "$PY2"/python -m verl.model_merger merge --backend fsdp \
    --local_dir "$LAST" --target_dir "$MERGED" >> "$LOGD/merge.log" 2>&1
  # Tokenizer files come from the base model snapshot, not from the merger's output: the merger runs
  # under verl2 (transformers 5.12) and writes a tokenizer_config the verl_old loader (4.56) rejects
  # with "'list' object has no attribute 'keys'". LoRA never touches the tokenizer, so the base
  # model's own files are both correct and loadable by every environment here.
  SNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/*/ | head -1)
  for f in tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json; do
    [ -f "$SNAP/$f" ] && cp -L "$SNAP/$f" "$MERGED/"
  done
  rm -f "$MERGED/chat_template.jinja"
fi
[ -d "$MERGED" ] || { say "merge FAILED, see $LOGD/merge.log"; exit 1; }

# ---- 4. gate ---------------------------------------------------------------
say "gate eval (six slates, both indexes)"
CUDA_VISIBLE_DEVICES=0 $PY scripts/rebuttal/title_lane_gate.py \
  --prefix ${PFX}_all --index-prefix ${PFX} --title-index-prefix ${PFX}title \
  --title-model "$MERGED" \
  --desc-model "$(ls -d $ROOT/checkpoints/${PFX}_multi_intent_merged_step* | tail -1)" \
  --n-rows 2048 --label ${PFX}_title_gate > "$LOGD/gate.log" 2>&1 || say "gate eval FAILED"
grep -aE 'parse|naming rate|point-at rate|R@5|GATE' "$LOGD/gate.log" | grep -av 'it/s' | tail -20
grep -aq 'GATE PASS' "$LOGD/gate.log" || { say "gate did not pass; not starting GRPO. See $LOGD/gate.log"; exit 0; }

# ---- 5. GRPO on the title pipeline ----------------------------------------
# Same recipe as every other run, three deliberate differences, all data-side rather than code-side:
# the naming dataset, the title-only embedding cache the reward scores against, and a shorter response
# cap because a title is 8-30 words where a description was 80-180.
say "GRPO 400 steps from the SFT policy"
mkdir -p logs/grpo_${PFX}_title/stdout
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
MODEL_PATH="$MERGED" \
DATA_DIR=$ROOT/data/processed/${PFX}_title_multi_intent_balanced_400 \
AMAZON_PRODUCT_EMBEDDING_CACHE=$TITLE_INDEX \
CKPT=$ROOT/checkpoints/${PFX}_title_grpo_400step \
EXPERIMENT_NAME=${PFX}_title_grpo_400step \
LOG_DIR=$ROOT/logs/grpo_${PFX}_title \
TOTAL_TRAINING_STEPS=400 SAVE_FREQ=50 \
RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_${PFX}_title \
bash scripts/run_amazon_multi_intent_grpo.sh \
  trainer.max_actor_ckpt_to_keep=2 data.max_response_length=192 \
  > logs/grpo_${PFX}_title/stdout/run.log 2>&1
say "GRPO exited"
say "ALL DONE"
