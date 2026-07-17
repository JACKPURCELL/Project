#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ubuntu/Project/checkpoints"
MODE="${1:---dry-run}"

if [[ "$MODE" != "--dry-run" && "$MODE" != "--execute" ]]; then
  echo "Usage: $0 [--dry-run|--execute]" >&2
  exit 2
fi

# Each entry is experiment:space-separated checkpoints to retain.
# The retained set is validation-best plus last, or the only checkpoint.
declare -A KEEP=(
  [grpo_amazon_direct_qwen3_4b]="30"
  [grpo_amazon_direct_qwen3_4b_100k_1ep_clean]="500 781"
  [grpo_amazon_paper_seq_lucene_meta_component_v2_qwen3_4b_ndcg1000]="100 250"
  [grpo_amazon_paper_seq_lucene_meta_component_v3_positive_qwen3_4b_ndcg1000]="150"
  [grpo_amazon_paper_seq_lucene_meta_concise_qwen3_4b_ndcg1000]="200 400"
  [grpo_amazon_paper_seq_lucene_meta_qwen3_4b_ndcg1000]="200 400"
  [grpo_amazon_paper_seq_qwen3_4b_ndcg50]="600 756"
  [grpo_amazon_semantic_qwen3_4b_ndcg2000_v1]="100 200"
  [grpo_amazon_semantic_smoke]="1"
  [grpo_amazon_seq_promptv2_10k_1step]="1"
  [grpo_amazon_seq_qwen3_4b_100k_ndcg50]="300 781"
  [grpo_mind_direct_qwen3_4b]="50 100"
  [grpo_mind_semantic_qwen3_4b_ndcg10_v3]="375"
  [grpo_mind_semantic_smoke1_v1]="1"
  [mind_semantic_qwen3_4b_intent_causal_400step]="350"
  [mind_semantic_qwen3_4b_intent_causal_reward_v2_400step]="125 375"
  [mind_semantic_qwen3_4b_userdesc_b2_smoke1]="1"
  [qwen3_4b_no_think_bm25_current_longex_sampleB_ndcg_t09_p095_k50_1ep]="500 699"
  [qwen3_4b_no_think_bm25_current_longq_1ep]="200 400"
  [sft_qwen3_4b_lora]="951"
)

is_kept() {
  local step="$1"
  local retained="$2"
  [[ " $retained " == *" $step "* ]]
}

delete_count=0
delete_bytes=0

for experiment in "${!KEEP[@]}"; do
  experiment_dir="$ROOT/$experiment"
  [[ -d "$experiment_dir" ]] || continue

  while IFS= read -r checkpoint; do
    step="${checkpoint##*/global_step_}"
    if is_kept "$step" "${KEEP[$experiment]}"; then
      continue
    fi

    bytes="$(du -sb "$checkpoint" | cut -f1)"
    printf 'DELETE\t%s\t%s bytes\n' "${checkpoint#$ROOT/}" "$bytes"
    delete_count=$((delete_count + 1))
    delete_bytes=$((delete_bytes + bytes))

    if [[ "$MODE" == "--execute" ]]; then
      rm -rf -- "$checkpoint"
    fi
  done < <(find "$experiment_dir" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' | sort -V)
done

printf 'SUMMARY\tmode=%s\tcheckpoints=%d\tbytes=%d\n' "$MODE" "$delete_count" "$delete_bytes"

