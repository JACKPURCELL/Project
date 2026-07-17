#!/usr/bin/env bash
# SFT warm-start with verl on 8x A100 80GB.
# Qwen3.5-2B (Instruct) + LoRA, chat `messages` parquet, loss on assistant turns only.
# Data: src/assemble_sft_verl.py -> sft_verl_{train,val}.parquet  (test held out, NOT used here).
#
# Run:  bash src/run_sft_verl.sh
# Resume is automatic (trainer.resume_mode=auto).
set -euo pipefail

PY=/home/ubuntu/miniconda3/envs/verl2/bin   # verl2 = transformers 5.12 (supports qwen3_5), vllm/verl intact
PROJ=/home/ubuntu/Project
DATA=$PROJ/data/processed
CKPT=$PROJ/checkpoints/sft_qwen3_4b_lora
NGPU=8

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# Bedrock token not needed for training; keep HF offline-friendly but allow first download.
export TOKENIZERS_PARALLELISM=false

mkdir -p "$CKPT"

# Notes on key fields (verified against installed verl 0.9.0.dev, see sft_trainer.py / configs):
#   data.messages_key=messages          our parquet column
#   data.max_length=1024                pad/truncate; our longest prompt ~350 words -> fits
#   data.micro_batch_size_per_gpu=8     per-GPU local batch
#   data.train_batch_size=256           global batch (256/ (8*8)=4 grad-accum steps)
#   model.lora_rank=16 / lora_alpha=32  LoRA (warm-start, keep base ability for RL)
#   model.target_modules=all-linear     LoRA on all linear layers
#   optim.lr=1e-4                        higher LR typical for LoRA
#   trainer.total_epochs=3
#   trainer.test_freq / save_freq        eval on val + checkpoint cadence
"$PY"/torchrun --standalone --nnodes=1 --nproc_per_node=$NGPU \
  -m verl.trainer.sft_trainer \
  data.train_files="$DATA/sft_verl_train.parquet" \
  data.val_files="$DATA/sft_verl_val.parquet" \
  data.messages_key=messages \
  data.max_length=1280 \
  data.truncation=right \
  data.train_batch_size=256 \
  data.micro_batch_size_per_gpu=8 \
  model.path=Qwen/Qwen3-4B-Instruct-2507 \
  model.lora_rank=16 \
  model.lora_alpha=32 \
  model.target_modules=all-linear \
  model.enable_gradient_checkpointing=true \
  engine.model_dtype=bfloat16 \
  engine.dtype=bfloat16 \
  optim.lr=1e-4 \
  optim.lr_scheduler_type=cosine \
  optim.lr_warmup_steps_ratio=0.03 \
  trainer.total_epochs=3 \
  trainer.project_name=sft-multi-intent \
  trainer.experiment_name=qwen3_4b_lora_r16 \
  trainer.default_local_dir="$CKPT" \
  trainer.logger=['console'] \
  trainer.save_freq=200 \
  trainer.test_freq=50 \
  trainer.n_gpus_per_node=$NGPU \
  trainer.nnodes=1 \
  trainer.seed=42
