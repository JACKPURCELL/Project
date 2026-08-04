"""Reproduce the training-time validation number for the MIND single-query policy.

Training reported ndcg_single = 0.410 at step 400 on its own val parquet with greedy decoding, but
the test-set eval of the merged checkpoint scored 0.084 with 48/64 generations unparseable. This
runs the merged checkpoint on the SAME val parquet through the SAME reward function to tell the two
apart: a low number here means the merge is bad, a high number means the test protocol/data differs.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main():
    import compute_mind_candidate_aware_intent_reward as R
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    ck = sys.argv[1] if len(sys.argv) > 1 else \
        "checkpoints/mind_single_query_multi_400step/global_step_400/actor/merged_hf"
    val = "data/processed/mind_single_query_multi_balanced_400/val-00000.parquet"
    df = pd.read_parquet(val)
    print(f"val rows {len(df)}", flush=True)

    tok = AutoTokenizer.from_pretrained(ck)
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for _, r in df.iterrows()]
    llm = LLM(model=ck, dtype="bfloat16", gpu_memory_utilization=0.22, max_model_len=14848,
              enforce_eager=True, tensor_parallel_size=1)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    del llm

    fn = getattr(R, "compute_score_single", None) or R.compute_score
    scores, parse, lens = [], [], []
    for (_, row), out in zip(df.iterrows(), outs):
        res = fn("mind_single_query", out.outputs[0].text, row["reward_model"]["ground_truth"],
                 rank_topk=10, ndcg_weight=0.6, semantic_weight=0.0, auc_weight=0.4,
                 format_weight=0.01)
        scores.append(res.get("ndcg_single", res.get("retrieval_reward", 0.0)))
        parse.append(res.get("parse_success", 0.0))
        lens.append(res.get("avg_query_length", 0.0))
    print(f"ndcg_single {np.mean(scores):.4f}  parse_success {np.mean(parse):.3f}  "
          f"mean words {np.mean(lens):.1f}")
    print("--- first generation ---")
    print(outs[0].outputs[0].text[:600])
    finish = [o.outputs[0].finish_reason for o in outs]
    print("finish reasons:", {r: finish.count(r) for r in set(finish)})


if __name__ == "__main__":
    main()
