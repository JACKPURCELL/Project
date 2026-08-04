"""Eyeball the three ESCI intent prompts on the base model before training."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    d = pd.read_parquet("data/processed/esci_multi_intent/test-00000.parquet")
    d["_i"] = d["extra_info"].map(lambda v: v["intent"])
    d["_q"] = d["extra_info"].map(lambda v: v["query_id"])
    qids = sorted(d["_q"].unique())[:5]
    sub = d[d["_q"].isin(qids)].sort_values(["_q", "_i"])

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for _, r in sub.iterrows()]
    llm = LLM(model="Qwen/Qwen3-4B-Instruct-2507", dtype="bfloat16", gpu_memory_utilization=0.28,
              max_model_len=1536, enforce_eager=True, tensor_parallel_size=1)
    out = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=384))
    for (_, r), g in zip(sub.iterrows(), out):
        gt = json.loads(r["reward_model"]["ground_truth"])
        print("=" * 90)
        print(f"QUERY: {gt['query']} | INTENT: {r['_i']} | n_pos: {len(gt['positives'])}")
        print(g.outputs[0].text.strip()[:900])


if __name__ == "__main__":
    main()
