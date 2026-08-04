"""A/B the trained MIND single-query policy on val rows vs test rows in ONE vLLM instance.

Val (balanced manifest) parses 100% and scores 0.406; the 2000-row test sample parsed 25%. Prompt
token lengths and system prompts are identical between the two parquets, so this rules config out
by generating both sets with the same engine and sampling params, and prints where the unparsed
generations actually stop.
"""
import glob
import re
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

    # user-message shape: same builder?
    vu, tu = val["prompt"].iloc[0][1]["content"], test["prompt"].iloc[0][1]["content"]
    print(f"user head equal: {vu[:200] == tu[:200]}")
    print("--- VAL user head ---");  print(vu[:300])
    print("--- TEST user head ---"); print(tu[:300])
    print("--- VAL user tail ---");  print(vu[-400:])
    print("--- TEST user tail ---"); print(tu[-400:])

    def render(df):
        return [tok.apply_chat_template([dict(m) for m in p], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
                for p in df["prompt"]]

    vp, tp = render(val), render(test)
    llm = LLM(model=ck, dtype="bfloat16", gpu_memory_utilization=0.40, max_model_len=14848,
              enforce_eager=True, tensor_parallel_size=1)
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384)
    outs = llm.generate(vp + tp, sp)
    del llm

    def report(name, os_):
        closed = [o for o in os_ if "</answer>" in o.outputs[0].text]
        lens = [len(o.outputs[0].token_ids) for o in os_]
        fin = [o.outputs[0].finish_reason for o in os_]
        print(f"\n[{name}] n={len(os_)} closed={len(closed)}/{len(os_)} "
              f"resp_tokens p50={np.median(lens):.0f} max={max(lens)} "
              f"finish={ {r: fin.count(r) for r in set(fin)} }")
        for o in os_:
            if "</answer>" not in o.outputs[0].text:
                t = o.outputs[0].text
                print(f"  UNCLOSED ({len(o.outputs[0].token_ids)} tok): {t[:180]!r} ... {t[-120:]!r}")
                break

    report("val", outs[:len(vp)])
    report("test", outs[len(vp):])


if __name__ == "__main__":
    main()
