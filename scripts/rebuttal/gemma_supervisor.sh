#!/usr/bin/env bash
# Unattended chain to the morning: finish the Amazon evaluation, put MIND back on the GPUs, and when
# MIND reaches 400 steps merge and evaluate it too, so both numbers exist without anyone watching.
#
# Each stage retries a bounded number of times and then records why it stopped. Nothing here retries
# forever: a restart loop that replayed the same failing batch is what cost twelve hours yesterday, so
# every loop has a cap and every cap writes a line saying it was hit.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
LOGD=$ROOT/logs/overnight
SUP=$LOGD/supervisor.log
ENV=/home/ubuntu/miniconda3/envs/verl_fsdp_gemma
export PATH="$ENV/bin:$PATH"
say(){ echo "[sup $(date '+%m-%d %H:%M:%S')] $*" >> "$SUP"; }
n(){ pgrep -f "$1" | wc -l | tr -d ' '; }
gpus_free(){ [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 20000 ]; }

# ---------------------------------------------------------------- 1. Amazon evaluation
say "waiting for the Amazon evaluation"
while [ "$(n '[d]ump_artifacts.py')" -gt 0 ]; do sleep 60; done
for try in 1 2 3; do
  if grep -aq "MACRO" "$LOGD/gemma_amazon_eval.log" 2>/dev/null; then break; fi
  say "Amazon evaluation produced no MACRO (attempt $try); retrying"
  until gpus_free; do sleep 30; done
  bash "$ROOT/scripts/rebuttal/run_gemma_amazon_eval.sh" > "$LOGD/gemma_amazon_eval.log" 2>&1
done
if grep -aq "MACRO" "$LOGD/gemma_amazon_eval.log"; then
  say "Amazon result: $(grep -a 'MACRO' "$LOGD/gemma_amazon_eval.log" | tail -1)"
else
  say "Amazon evaluation failed three times; see $LOGD/gemma_amazon_eval.log"
fi

# ---------------------------------------------------------------- 2. MIND training
until gpus_free; do sleep 30; done
sleep 60
say "restarting MIND"
nohup bash "$ROOT/scripts/rebuttal/gemma_watchdog4.sh" > /dev/null 2>&1 &
sleep 600

step_of(){ tail -1 "$ROOT/checkpoints/gemma4_grpo_mind/history.jsonl" 2>/dev/null \
           | grep -oE '"step": [0-9]+' | grep -oE '[0-9]+'; }
LAST=-1; DEAD=0
while true; do
  sleep 300
  S=$(step_of); S=${S:-0}
  [ "$S" -ge 400 ] && { say "MIND reached step $S"; break; }
  if [ "$(n '[g]emma_grpo.py')" -eq 0 ] && [ "$(n '[g]emma_watchdog4')" -eq 0 ]; then
    DEAD=$((DEAD + 1))
    say "MIND and its watchdog are both gone at step $S (recovery $DEAD)"
    [ "$DEAD" -ge 3 ] && { say "giving up on MIND; Amazon results still stand"; break; }
    until gpus_free; do sleep 30; done
    nohup bash "$ROOT/scripts/rebuttal/gemma_watchdog4.sh" > /dev/null 2>&1 &
    sleep 600
  fi
  [ "$S" -gt "$LAST" ] && { LAST=$S; DEAD=0; }
done

# ---------------------------------------------------------------- 3. MIND merge and evaluation
S=$(step_of); S=${S:-0}
if [ "$S" -lt 200 ]; then
  say "MIND stopped at step $S, too early to evaluate; nothing further"
  say "=== SUPERVISOR DONE ==="; exit 0
fi
while [ "$(n '[g]emma_grpo.py')" -gt 0 ]; do sleep 60; done
LASTCK=$(ls -d "$ROOT"/checkpoints/gemma4_grpo_mind/step_* 2>/dev/null | sed 's|.*step_||' | sort -n | tail -1)
say "merging MIND adapter at step $LASTCK"
CUDA_VISIBLE_DEVICES="" "$ENV/bin/python" \
  /tmp/claude-1000/-home-ubuntu-Project/2b7a8d12-c3d0-4f29-84b9-b245c50b1e7e/scratchpad/merge_lora.py \
  "$ROOT/checkpoints/gemma4_e4b_text" \
  "$ROOT/checkpoints/gemma4_grpo_mind/step_$LASTCK" \
  "$ROOT/checkpoints/gemma4_grpo_mind_merged" >> "$LOGD/merge_mind_lora.log" 2>&1
# transformers drops the shared-KV layers' k_norm when saving; vLLM refuses to load without it
CUDA_VISIBLE_DEVICES="" "$ENV/bin/python" \
  /tmp/claude-1000/-home-ubuntu-Project/2b7a8d12-c3d0-4f29-84b9-b245c50b1e7e/scratchpad/fix_merged.py \
  "$ROOT/checkpoints/gemma4_e4b_text" "$ROOT/checkpoints/gemma4_grpo_mind_merged" \
  >> "$LOGD/merge_mind_lora.log" 2>&1
say "merge rc=$?"

until gpus_free; do sleep 30; done
say "evaluating MIND"
( export PYTHONPATH="$ROOT/src:$ROOT/scripts/rebuttal"
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export AMAZON_EMBEDDING_URL=http://127.0.0.1:8001
  export MIND_NEWS_EMBEDDING_CACHE=$ROOT/data/processed/mind_qwen3_embedding_4b
  CUDA_VISIBLE_DEVICES=7 "$ENV/bin/python" scripts/rebuttal/dump_artifacts.py \
    --task mind --arm gemma4_intentq --mode perintent \
    --checkpoint "$ROOT/checkpoints/gemma4_grpo_mind_merged" \
    --out results/rebuttal/raw/mind__gemma4_intentq --gpu-mem 0.35 --max-num-seqs 16
) > "$LOGD/gemma_mind_eval.log" 2>&1
say "MIND evaluation rc=$? : $(grep -a 'MACRO' "$LOGD/gemma_mind_eval.log" | tail -1)"
say "=== SUPERVISOR DONE ==="
