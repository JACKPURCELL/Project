#!/usr/bin/env bash
# Gemma 4 E4B GRPO on Amazon Beauty 2023 and MIND: same data, reward and step budget as the published
# Qwen3-4B runs, so only the policy differs.
#
# The policy is checkpoints/gemma4_e4b_text, the text tower lifted out of google/gemma-4-E4B-it. Four
# things had to be fixed to get here and each is worth not rediscovering:
#
#   ninja missing        vLLM builds a kernel at startup; exporting the interpreter path is not enough,
#                        PATH has to carry the environment's bin.
#   incomplete snapshot  HF_HUB_OFFLINE=1 rejects a snapshot missing .gitattributes and README.md even
#                        when every weight file is there.
#   flash-attn head dim  the multimodal graph exceeds flash-attn's 256 limit. The text tower is exactly
#                        256, so flash attention works again once the towers are gone.
#   token soup           this is the one that mattered. verl's FSDP-to-vLLM weight sync silently
#                        produced gibberish from Gemma4ForConditionalGeneration - a plain vLLM server on
#                        the same checkpoint answered fine, but inside verl parse_success sat at 0.000
#                        and training ran on a reward that was always zero. Extracting the text tower
#                        fixed it: 8/8 parse on real training prompts.
#
# Nothing here edits /home/ubuntu/verl, which every environment on this box imports, including the
# verl_old that runs all the Qwen work.
#
# Each dataset is tried on the fast configuration first and falls back to a conservative one, and both
# attempts are gated on parse_success at the pre-training validation: a run whose policy cannot answer
# in the expected shape has no reward signal, and last time that failure looked exactly like a healthy
# run for 400 steps.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
LOGD=$ROOT/logs/overnight; mkdir -p "$LOGD"
ENVN=verl_fsdp_gemma
GPY=/home/ubuntu/miniconda3/envs/$ENVN/bin/python
export PATH="/home/ubuntu/miniconda3/envs/$ENVN/bin:$PATH"
MODEL=$ROOT/checkpoints/gemma4_e4b_text
say(){ echo "[gemma $(date '+%m-%d %H:%M:%S')] $*"; }
last_step(){ grep -aoE 'training/global_step:[0-9]+' "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }
parse_rate(){ grep -aoE 'parse_success/mean@1:np\.float64\(([0-9.]+)\)' "$1" 2>/dev/null | tail -1 \
              | grep -oE '[0-9.]+' | tail -1; }

FAST=(actor_rollout_ref.model.use_remove_padding=True)
SAFE=(+actor_rollout_ref.model.override_config.attn_implementation=sdpa
      actor_rollout_ref.model.use_remove_padding=False
      actor_rollout_ref.actor.fsdp_config.param_offload=True
      actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
      actor_rollout_ref.rollout.gpu_memory_utilization=0.22
      actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192
      actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192
      actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192)

# A run is healthy if it reached at least one step and the policy parsed at validation. Zero parse is
# treated as a failure even when the process is still alive, because the reward is then identically
# zero and 400 steps of that teaches nothing.
check(){   # log  -> 0 healthy
  local L=$1 s p
  s=$(last_step "$L"); p=$(parse_rate "$L")
  say "  reached step ${s:-0}, parse ${p:-n/a}"
  [ -n "$s" ] && [ "${s:-0}" -ge 1 ] || return 1
  [ -n "$p" ] || return 1
  awk -v x="$p" 'BEGIN{exit !(x>0)}'
}

run_amazon(){   # cfg-name  extra-args...
  local tag=$1; shift
  say "Amazon Beauty 2023 ($tag)"
  ( export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
    export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
    export VLLM_USE_FLASHINFER_SAMPLER=0
    PY=$GPY MODEL_PATH=$MODEL \
    CKPT=$ROOT/checkpoints/amazon_multi_intent_gemma4_400step \
    EXPERIMENT_NAME=amazon_multi_intent_gemma4_400step \
    TOTAL_TRAINING_STEPS=400 SAVE_FREQ=50 \
    RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_gemma_amazon \
    bash scripts/run_amazon_multi_intent_grpo.sh "$@" \
      trainer.total_epochs=4 data.dataloader_num_workers=2 trainer.max_actor_ckpt_to_keep=4
  ) > "$LOGD/gemma_amazon_400.log" 2>&1
}

run_mind(){
  local tag=$1; shift
  say "MIND ($tag)"
  ( export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
    export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
    export VLLM_USE_FLASHINFER_SAMPLER=0
    PY=$GPY \
    EXPERIMENT=mind_candidate_aware_intent_next1_v7_subcat_gemma4_400step \
    SAVE_FREQ=50 \
    RAY_ADDRESS=local RAY_TMPDIR=/tmp/ray_gemma_mind \
    bash scripts/run_mind_v7_subcat.sh "actor_rollout_ref.model.path=$MODEL" "$@" \
      trainer.total_epochs=4 data.dataloader_num_workers=2 trainer.max_actor_ckpt_to_keep=4
  ) > "$LOGD/gemma_mind_400.log" 2>&1
}

run_amazon fast "${FAST[@]}"
if ! check "$LOGD/gemma_amazon_400.log"; then
  say "  fast config unhealthy, retrying Amazon on the conservative one"
  cp "$LOGD/gemma_amazon_400.log" "$LOGD/gemma_amazon_400.fast.log"
  run_amazon safe "${SAFE[@]}"
  check "$LOGD/gemma_amazon_400.log" || say "  Amazon failed on both configurations"
fi
say "Amazon finished at step $(last_step "$LOGD/gemma_amazon_400.log") of 400"

while pgrep -f "[m]ain_ppo" >/dev/null; do sleep 30; done; sleep 30

run_mind fast "${FAST[@]}"
if ! check "$LOGD/gemma_mind_400.log"; then
  say "  fast config unhealthy, retrying MIND on the conservative one"
  cp "$LOGD/gemma_mind_400.log" "$LOGD/gemma_mind_400.fast.log"
  run_mind safe "${SAFE[@]}"
  check "$LOGD/gemma_mind_400.log" || say "  MIND failed on both configurations"
fi
say "MIND finished at step $(last_step "$LOGD/gemma_mind_400.log") of 400"
say "=== GEMMA RUNS DONE ==="
