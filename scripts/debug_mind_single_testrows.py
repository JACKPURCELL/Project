"""Which test rows make the trained MIND single-query policy degenerate?

Val (128 rows from the balanced manifest) parses 100% at 0.406; a 64-row test sample parses only
25%. Compare prompt length / candidate-pool size / history length between the rows that parse and
the rows that loop, and check whether the two parquets even share the same prompt template.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    ck = "checkpoints/mind_single_query_multi_400step/global_step_400/actor/merged_hf"
    tok = AutoTokenizer.from_pretrained(ck)

    val = pd.read_parquet("data/processed/mind_single_query_multi_balanced_400/val-00000.parquet")
    test = pd.concat([pd.read_parquet(p) for p in
                      sorted(glob.glob("data/processed/mind_single_query_multi_next1/test-*.parquet"))],
                     ignore_index=True)
    rng = np.random.default_rng(42)
    test = test.iloc[rng.choice(len(test), size=2000, replace=False)].reset_index(drop=True).head(64)

    # do the two parquets use the same system prompt?
    same = val["prompt"].iloc[0][0]["content"] == test["prompt"].iloc[0][0]["content"]
    print(f"same system prompt: {same}")
    if not same:
        print("--- VAL system prompt head ---")
        print(val["prompt"].iloc[0][0]["content"][:400])
        print("--- TEST system prompt head ---")
        print(test["prompt"].iloc[0][0]["content"][:400])

    def toklen(p):
        return len(tok.apply_chat_template([dict(m) for m in p], tokenize=True,
                                           add_generation_prompt=True, enable_thinking=False))

    val_len = np.array([toklen(p) for p in val["prompt"]])
    test_len = np.array([toklen(p) for p in test["prompt"]])
    print(f"val prompt tokens   p50 {np.median(val_len):.0f} max {val_len.max()}")
    print(f"test prompt tokens  p50 {np.median(test_len):.0f} max {test_len.max()}")

    prompts = [tok.apply_chat_template([dict(m) for m in p], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for p in test["prompt"]]
    llm = LLM(model=ck, dtype="bfloat16", gpu_memory_utilization=0.22, max_model_len=14848,
              enforce_eager=True, tensor_parallel_size=1)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
    del llm

    ok, bad = [], []
    for i, o in enumerate(outs):
        closed = "</answer>" in o.outputs[0].text
        (ok if closed else bad).append(i)
    print(f"closed </answer>: {len(ok)}/{len(outs)}  finish reasons "
          f"{ {r: [o.outputs[0].finish_reason for o in outs].count(r) for r in {o.outputs[0].finish_reason for o in outs}} }")
    if bad:
        print(f"prompt tokens  parsed p50 {np.median(test_len[ok]) if ok else -1:.0f} | "
              f"unparsed p50 {np.median(test_len[bad]):.0f}")
    ncand = np.array([len(json.loads(r["reward_model"]["ground_truth"])["candidate_items"])
                      for _, r in test.iterrows()])
    if bad:
        print(f"candidates     parsed p50 {np.median(ncand[ok]) if ok else -1:.0f} | "
              f"unparsed p50 {np.median(ncand[bad]):.0f}")


if __name__ == "__main__":
    main()
