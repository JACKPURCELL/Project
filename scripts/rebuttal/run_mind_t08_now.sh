#!/usr/bin/env bash
# MIND's second pass, run beside the s14 trainer.
#
# Two things make this awkward and both are the trainer's doing, not a shortage of memory. MIND's
# prompts run to 13,312 tokens against Beauty's 4,608, so the weights and the prefill activations have
# to leave room for a KV cache on top - hence tensor parallelism over two GPUs, which halves the
# weights per device rather than raising the per-device footprint. And vLLM refuses to start if free
# memory moves while it profiles, which the trainer's rollout engine does every time it sleeps or
# wakes: one attempt saw free memory go from 25.0GB to 42.6GB mid-profile. That is a race, not a
# limit, so this retries until a profiling window happens to be quiet, and gives up to the queue if
# none is.
set -u
cd /home/ubuntu/Project
export PATH="/home/ubuntu/miniconda3/envs/verl_old/bin:$PATH"
export PYTHONPATH=/home/ubuntu/Project/src:/home/ubuntu/Project/scripts/rebuttal
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=6,7
PY=/home/ubuntu/miniconda3/envs/verl_old/bin/python
OUT=results/rebuttal/raw/mind__intentq_t08

for attempt in $(seq 1 40); do
  echo "[mind $(date +%H:%M:%S)] attempt $attempt"
  $PY scripts/rebuttal/dump_artifacts.py --task mind --arm intentq_t08 --mode perintent \
    --checkpoint /home/ubuntu/Project/checkpoints/mind_candidate_aware_intent_next1_v7_subcat_400step/global_step_400/actor/merged_hf \
    --out "$OUT" --temperature 0.8 --seed 1 --gpu-mem 0.20 --tp 2 --max-num-seqs 16
  [ -s "$OUT.jsonl" ] && { echo "[mind $(date +%H:%M:%S)] dump ok on attempt $attempt"; break; }
  # once the trainer is gone the GPUs are quiet and one more attempt is all it takes
  pgrep -f "[m]ain_ppo" >/dev/null || sleep 30
  sleep 60
done

[ -s "$OUT.jsonl" ] || { echo "[mind] never got a quiet profiling window"; exit 1; }
$PY scripts/rebuttal/bestof2_from_dumps.py --task mind \
  --pass1 results/rebuttal/raw/mind__intentq --pass2 "$OUT" | tee results/rebuttal/bestof2_mind.txt
echo "=== MIND BESTOF2 DONE ==="
