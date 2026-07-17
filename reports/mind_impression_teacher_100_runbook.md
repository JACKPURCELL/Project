# MIND Impression Teacher 100-Sample Eval

Goal: test whether a larger Qwen teacher is actually better than the 4B policy on the same MIND impression retrieval task before building OPD.

Task:

```text
history-only input -> one internal BM25 query -> hidden current-impression candidate pool -> clicked news target -> NDCG@5
```

The model never sees candidate ids, candidate titles, or target ids.

## Data

Use the prepared MIND impression dataset:

```bash
python src/prepare_mind_impression_grpo_data.py \
  --out_dir data/processed/mind_impression_grpo_history
```

Expected sizes:

```text
train 133,716
val     7,735
test   15,514
```

Create or reuse the fixed 100-sample eval set:

```bash
PYTHONPATH=/home/ubuntu/Project/src \
python scripts/eval_mind_impression_teacher_100.py \
  --data data/processed/mind_impression_grpo_history/val.parquet \
  --sample_path reports/mind_impression_teacher_100/sample_100.jsonl \
  --sample_size 100 \
  --prepare_only
```

## 1. Run 4B Baseline

```bash
PYTHONPATH=/home/ubuntu/Project/src \
python scripts/eval_mind_impression_teacher_100.py \
  --data data/processed/mind_impression_grpo_history/val.parquet \
  --sample_path reports/mind_impression_teacher_100/sample_100.jsonl \
  --out_csv reports/mind_impression_teacher_100/qwen3_4b_zero_shot.csv \
  --summary_json reports/mind_impression_teacher_100/qwen3_4b_zero_shot_summary.json \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --mode zero_shot \
  --tensor_parallel_size 1 \
  --max_model_len 4096 \
  --max_tokens 256 \
  --temperature 0.6 \
  --top_p 0.95 \
  --top_k 20 \
  --min_p 0 \
  --repetition_penalty 1.05
```

## 2. Run Qwen 30B-A3B Zero-Shot

Use the same `sample_100.jsonl` so the comparison is paired by `sample_id`.

```bash
PYTHONPATH=/home/ubuntu/Project/src \
python scripts/eval_mind_impression_teacher_100.py \
  --data data/processed/mind_impression_grpo_history/val.parquet \
  --sample_path reports/mind_impression_teacher_100/sample_100.jsonl \
  --out_csv reports/mind_impression_teacher_100/qwen3_30b_a3b_zero_shot.csv \
  --summary_json reports/mind_impression_teacher_100/qwen3_30b_a3b_zero_shot_summary.json \
  --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --mode zero_shot \
  --tensor_parallel_size 4 \
  --max_model_len 4096 \
  --max_tokens 256 \
  --temperature 0.6 \
  --top_p 0.95 \
  --top_k 20 \
  --min_p 0 \
  --repetition_penalty 1.05
```

If memory allows, `tensor_parallel_size=2` is also fine. On 80GB GPUs, start with 4.

## 3. Optional OPD Rewrite Test

This tests whether 30B can improve the 4B on-policy query after seeing only reward feedback.

```bash
PYTHONPATH=/home/ubuntu/Project/src \
python scripts/eval_mind_impression_teacher_100.py \
  --data data/processed/mind_impression_grpo_history/val.parquet \
  --sample_path reports/mind_impression_teacher_100/sample_100.jsonl \
  --out_csv reports/mind_impression_teacher_100/qwen3_30b_a3b_rewrite_4b.csv \
  --summary_json reports/mind_impression_teacher_100/qwen3_30b_a3b_rewrite_4b_summary.json \
  --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --mode rewrite \
  --student_csv reports/mind_impression_teacher_100/qwen3_4b_zero_shot.csv \
  --tensor_parallel_size 4 \
  --max_model_len 4096 \
  --max_tokens 256 \
  --temperature 0.6 \
  --top_p 0.95 \
  --top_k 20 \
  --min_p 0 \
  --repetition_penalty 1.05
```

## 4. Run Claude Sonnet Zero-Shot

This uses AWS Bedrock and does not require GPUs. It expects Bedrock credentials in the environment.
Use `--strict_json_prompt`; Sonnet otherwise sometimes emits an unquoted Boolean expression as the JSON value.

```bash
PYTHONPATH=/home/ubuntu/Project/src \
python scripts/eval_mind_impression_teacher_100.py \
  --provider bedrock \
  --data data/processed/mind_impression_grpo_history/val.parquet \
  --sample_path reports/mind_impression_teacher_100/sample_100.jsonl \
  --out_csv reports/mind_impression_teacher_100/sonnet_zero_shot_strict.csv \
  --summary_json reports/mind_impression_teacher_100/sonnet_zero_shot_strict_summary.json \
  --model us.anthropic.claude-sonnet-4-6 \
  --mode zero_shot \
  --workers 4 \
  --max_tokens 256 \
  --temperature 0.6 \
  --repetition_penalty 1.05 \
  --strict_json_prompt
```

## 5. Compare

```bash
python scripts/compare_mind_teacher_results.py \
  --base_csv reports/mind_impression_teacher_100/qwen3_4b_zero_shot.csv \
  --candidate_csv reports/mind_impression_teacher_100/qwen3_30b_a3b_zero_shot.csv \
  --out_json reports/mind_impression_teacher_100/compare_30b_vs_4b.json
```

```bash
python scripts/compare_mind_teacher_results.py \
  --base_csv reports/mind_impression_teacher_100/qwen3_4b_zero_shot.csv \
  --candidate_csv reports/mind_impression_teacher_100/qwen3_30b_a3b_rewrite_4b.csv \
  --out_json reports/mind_impression_teacher_100/compare_30b_rewrite_vs_4b.json
```

```bash
python scripts/compare_mind_teacher_results.py \
  --base_csv reports/mind_impression_teacher_100/qwen3_4b_zero_shot.csv \
  --candidate_csv reports/mind_impression_teacher_100/sonnet_zero_shot_strict.csv \
  --out_json reports/mind_impression_teacher_100/compare_sonnet_vs_4b.json
```

Decision rule:

```text
If 30B zero-shot mean NDCG@5 > 4B by a visible margin, use 30B as a distillation teacher.
If 30B rewrite improves >40% of samples and mean NDCG@5 increases, OPD is worth scaling.
If both are flat, skip OPD for now and run direct GRPO on MIND.
```

Main output columns:

```text
sample_id
model
mode
user_id
impression_id
n_candidates
target_titles
raw_output
query
parse_success
rank
retrieval_reward
recall@1 / recall@5 / recall@10
ndcg@1 / ndcg@5 / ndcg@10
```
