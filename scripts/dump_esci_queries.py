"""Dump what the trained ESCI policy actually writes, next to the shopper's raw query.

The step-400 test eval reported mean lengths of 4 / 5 / 34 words for exact / substitute /
complement, versus 56 / 44 / 59 at step 220 -- i.e. the policy learned to *stop* paraphrasing on
exact. This prints the generations so that claim rests on text, not on a length statistic.
"""
import argparse, json
from pathlib import Path

import pandas as pd

from eval_esci_multi_intent import parse_query  # noqa: E402

INTENTS = ["exact", "substitute", "complement"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-glob", default="data/processed/esci_multi_intent/test-*.parquet")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--gpu-mem", type=float, default=0.17)
    ap.add_argument("--max-model-len", type=int, default=1536)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(Path().glob(args.test_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    df["_qid"] = df["extra_info"].map(lambda v: v["query_id"])
    qids = sorted(df["_qid"].unique())[: args.n]
    sample = df[df["_qid"].isin(set(qids))].reset_index(drop=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for _, r in sample.iterrows()]
    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, enforce_eager=True, tensor_parallel_size=1)
    gen = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))

    out: dict[str, dict] = {}
    for (_, row), g in zip(sample.iterrows(), gen):
        gt = json.loads(row["reward_model"]["ground_truth"])
        rec = out.setdefault(row["_qid"], {"raw": gt["query"]})
        rec[row["_intent"]] = parse_query(g.outputs[0].text)

    lines = [f"# What the trained ESCI policy writes ({args.checkpoint})", ""]
    for qid, rec in out.items():
        lines.append(f"**raw query:** `{rec['raw']}`  ")
        for it in INTENTS:
            lines.append(f"- {it}: `{rec.get(it, '')}`")
        lines.append("")
    Path(args.out).write_text("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
