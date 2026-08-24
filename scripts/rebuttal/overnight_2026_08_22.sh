#!/usr/bin/env bash
# Overnight run for 2026-08-22, unattended.
#
#   1. slate / group reward, 400 steps        - the direction-B method work, last attempt stopped at 120
#   2. pick an environment that can train Gemma 4
#   3. google/gemma-4-E4B-it GRPO on Amazon Beauty 2023
#   4. google/gemma-4-E4B-it GRPO on MIND
#
# Stages are independent: one failing is logged and the next still runs, because the point of the night
# is to come back to as many finished runs as possible, not to a chain that stopped at the first
# problem. Every stage reports the last global step it reached, which is the number that says whether a
# run finished or was cut off - three runs this week exited early and looked clean.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
LOGD=$ROOT/logs/overnight; mkdir -p "$LOGD"
say(){ echo "[night $(date '+%m-%d %H:%M:%S')] $*"; }

last_step(){ grep -aoE 'training/global_step:[0-9]+' "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }

wait_gpus(){   # never matches its own command line: the pattern is bracketed and appears nowhere else
  while pgrep -f "[m]ain_ppo" >/dev/null || pgrep -f "[g]emma_smoke" >/dev/null; do sleep 60; done
  sleep 30
}

# ---------------------------------------------------------------- 1. slate, 400 steps
# total_epochs=4 rather than 2. The train split holds 10,171 shoppers, so at batch 32 an epoch is 317
# steps and two epochs should already cover 400 - but this run has now twice stopped short (98, then
# 120) and the epoch bound is the one thing that has caused it before, so it is set well clear of the
# step budget instead of just clear of it. The log also goes somewhere verl does not write: last time
# the chain pointed the run's stdout at LOG_DIR/stdout/run.log, which verl overwrites with its own
# handler, and the reason the run stopped was lost with it.
say "stage 1: slate 400 steps"
SLATE_LOG=$LOGD/slate_400.log
(
  export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
  export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
  export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
  export TOKENIZERS_PARALLELISM=false
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPUS=8 GPU_MEM_UTIL=0.35 \
  MODEL_PATH=Qwen/Qwen3-4B-Instruct-2507 \
  DATA_DIR=$ROOT/data/processed/b14_slate_grpo_balanced_400 \
  AMAZON_PRODUCT_EMBEDDING_CACHE=$ROOT/data/processed/b14title_qwen3_embedding_4b \
  CKPT=$ROOT/checkpoints/b14_slate_400step EXPERIMENT_NAME=b14_slate_400step \
  LOG_DIR=$ROOT/logs/grpo_b14_slate \
  TOTAL_TRAINING_STEPS=400 SAVE_FREQ=50 \
  RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_b14_slate \
  bash scripts/run_slate_grpo.sh trainer.max_actor_ckpt_to_keep=4 data.max_response_length=256 \
    trainer.total_epochs=4 data.dataloader_num_workers=2
) > "$SLATE_LOG" 2>&1
say "stage 1 done, last step $(last_step "$SLATE_LOG") of 400"

# ---------------------------------------------------------------- 2. pick a Gemma-capable environment
# Both verl2 (transformers 5.13) and verl_fsdp_gemma (5.5.3) import Gemma4ForConditionalGeneration, so
# no new environment is needed; what decides it is whether vLLM in that environment can actually serve
# the checkpoint, which is what the smoke checks. Tried in order, first one that answers wins.
say "stage 2: choosing an environment for Gemma 4"
cat > "$LOGD/gemma_smoke.py" <<'PY'
import os
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")


def main():
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    m = "google/gemma-4-E4B-it"
    llm = LLM(model=m, dtype="bfloat16", gpu_memory_utilization=0.5, max_model_len=4096,
              enforce_eager=True, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(m)
    p = tok.apply_chat_template([{"role": "user", "content": "Reply with the single word OK."}],
                                tokenize=False, add_generation_prompt=True)
    print("GEN:", llm.generate([p], SamplingParams(temperature=0.0, max_tokens=16))[0].outputs[0].text)
    print("SMOKE OK")


if __name__ == "__main__":
    main()
PY

GEMMA_ENV=""
for E in verl2 verl_fsdp_gemma; do
  say "  smoke in $E"
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 timeout 3600 \
    "/home/ubuntu/miniconda3/envs/$E/bin/python" "$LOGD/gemma_smoke.py" \
    > "$LOGD/gemma_smoke_$E.log" 2>&1
  if grep -q "SMOKE OK" "$LOGD/gemma_smoke_$E.log"; then GEMMA_ENV=$E; say "  -> $E works"; break; fi
  say "  -> $E cannot serve it, see $LOGD/gemma_smoke_$E.log"
done

if [ -z "$GEMMA_ENV" ]; then
  say "no environment can serve google/gemma-4-E4B-it; stages 3 and 4 skipped"
  say "=== NIGHT DONE ==="
  exit 0
fi

# ---------------------------------------------------------------- 3 & 4. Gemma 4 on Amazon and MIND
# Same data, same reward, same step budget as the published Qwen3-4B runs; only the policy changes,
# which is what makes the two comparable. The reward reaches the embedding server over HTTP, so it does
# not care which environment the trainer runs in.
GPY=/home/ubuntu/miniconda3/envs/$GEMMA_ENV/bin/python
MODEL=google/gemma-4-E4B-it

say "stage 3: Gemma 4 on Amazon Beauty 2023"
AM_LOG=$LOGD/gemma_amazon_400.log
(
  export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
  PY=$GPY MODEL_PATH=$MODEL \
  CKPT=$ROOT/checkpoints/amazon_multi_intent_gemma4_400step \
  EXPERIMENT_NAME=amazon_multi_intent_gemma4_400step \
  TOTAL_TRAINING_STEPS=400 SAVE_FREQ=50 \
  RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_gemma_amazon \
  bash scripts/run_amazon_multi_intent_grpo.sh \
    trainer.total_epochs=4 data.dataloader_num_workers=2 trainer.max_actor_ckpt_to_keep=4
) > "$AM_LOG" 2>&1
say "stage 3 done, last step $(last_step "$AM_LOG") of 400"

wait_gpus

say "stage 4: Gemma 4 on MIND"
MD_LOG=$LOGD/gemma_mind_400.log
(
  export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
  PY=$GPY \
  EXPERIMENT=mind_candidate_aware_intent_next1_v7_subcat_gemma4_400step \
  SAVE_FREQ=50 \
  RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_gemma_mind \
  bash scripts/run_mind_v7_subcat.sh \
    "actor_rollout_ref.model.path=$MODEL" \
    trainer.total_epochs=4 data.dataloader_num_workers=2 trainer.max_actor_ckpt_to_keep=4
) > "$MD_LOG" 2>&1
say "stage 4 done, last step $(last_step "$MD_LOG") of 400"

say "=== NIGHT DONE ==="
say "slate  $(last_step "$SLATE_LOG")/400   $SLATE_LOG"
say "amazon $(last_step "$AM_LOG")/400   $AM_LOG"
say "mind   $(last_step "$MD_LOG")/400   $MD_LOG"
