"""MIND single-query policy scored under the *per-intent* protocol of the main results table.

Why this exists: the single-query arms were previously only measurable under their own protocol
(2000 impressions, union-of-intent-matched-clicks target), which gives one aggregate number and no
per-intent columns, so §5.1 had to carry them as `n/a n/a n/a n/a` plus a footnote warning that the
number is not subtractable from the per-intent rows.

This script removes that mismatch. It holds the evaluation completely fixed and varies only where the
query comes from:

  * the sample is the SAME 512-per-intent balanced draw as `eval_candidate_aware_testset.py`
    (same INTENTS order, same `default_rng(42)` call sequence, so the drawn rows are identical);
  * relevance is the SAME per-intent ground truth (that intent's `target_items` inside that intent's
    `candidate_items`), taken from the per-intent test row;
  * only the query differs: instead of a query written for this intent, we use the ONE query the
    single-query policy writes for that impression, looked up by `impression_id`.

Every per-intent test impression has a single-query counterpart (verified: coverage 1.000 on all four
intents), so nothing is dropped. One query is generated per unique impression and reused across the
intents it appears under, which is also exactly how the arm would be deployed.

Reports `strict` (the training reward's parser, unclosed `<answer>` scores 0) and `salvaged` side by
side, because this policy's run-on generations sometimes hit the 384-token budget.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input

# Must match eval_candidate_aware_testset.py exactly: the rng is advanced once per intent in this
# order, so any reordering would draw a different sample and break comparability with the main table.
INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]


def parse_query(text: str, max_tokens: int = 220, salvage: bool = False) -> str:
    """Extract the query. `salvage=False` mirrors the training reward: an unclosed `<answer>` (the
    signature of a generation that ran past its token budget) yields "" and is scored 0."""
    raw = text or ""
    s = raw.find("<answer>")
    if s < 0:
        return ""
    s += len("<answer>")
    e = raw.find("</answer>", s)
    body = raw[s:] if e < 0 else raw[s:e]
    try:
        obj = json.loads(body.strip())
        v = obj.get("query") if isinstance(obj, dict) else None
    except Exception:
        if not salvage:
            return ""
        m = (re.search(r'"query"\s*:\s*"(.*?)"\s*[},]', body, re.S)
             or re.search(r'"query"\s*:\s*"(.*)', body, re.S))
        v = m.group(1) if m else None
    if not isinstance(v, str) or not v.strip():
        return ""
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(words[:max_tokens]) if len(words) > max_tokens else v.strip()


def ndcg(ranked, targets, k=10):
    if not targets:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in targets)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(targets), k) + 1))
    return dcg / idcg if idcg else 0.0


def recall(ranked, targets, k):
    return len(set(ranked[:k]) & targets) / len(targets) if targets else 0.0


def load(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no parquet matched {pattern}")
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="Qwen/Qwen3-4B-Instruct-2507",
                    help="single-query policy; default = untrained base")
    ap.add_argument("--per-intent-glob",
                    default="data/processed/mind_candidate_aware_intent_next1_v7/test-*.parquet",
                    help="supplies the sample and the per-intent ground truth")
    ap.add_argument("--single-glob",
                    default="data/processed/mind_single_query_multi_next1/test-*.parquet",
                    help="supplies the single-query prompts")
    ap.add_argument("--per-intent", type=int, default=512)
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    ap.add_argument("--max-tokens", type=int, default=384,
                    help="384 = the training-time max_response_length")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    per = load(args.per_intent_glob)
    per["_intent"] = per["extra_info"].map(lambda v: v["intent"])
    per["_imp"] = per["extra_info"].map(lambda v: v["impression_id"])
    true_freq = Counter(per["_intent"])

    # Identical draw to the per-intent eval: same seed, same per-intent order, same call sequence.
    rng = np.random.default_rng(42)
    picks = []
    for it in INTENTS:
        sub = per[per["_intent"] == it]
        n = min(args.per_intent, len(sub))
        picks.append(sub.loc[rng.choice(sub.index.to_numpy(), size=n, replace=False)])
    sample = pd.concat(picks, ignore_index=True)

    single = load(args.single_glob)
    single["_imp"] = single["extra_info"].map(lambda v: v["impression_id"])
    single = single.drop_duplicates("_imp").set_index("_imp")

    need = sample["_imp"].unique().tolist()
    missing = [i for i in need if i not in single.index]
    if missing:
        raise SystemExit(f"{len(missing)}/{len(need)} sampled impressions have no single-query row; "
                         "the two test sets are not aligned, refusing to report a partial number")
    print(f"sampled {len(sample)} per-intent rows over {len(need)} unique impressions; "
          f"true test freq {dict(true_freq)}", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    prompts = [tok.apply_chat_template([dict(m) for m in single.loc[i, "prompt"]], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for i in need]
    llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=13312, enforce_eager=True, tensor_parallel_size=1)
    gen = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0,
                                               max_tokens=args.max_tokens))
    del llm
    raw = {i: g.outputs[0].text for i, g in zip(need, gen)}
    truncated = sum(1 for g in gen if g.outputs[0].finish_reason == "length")
    print(f"truncated (hit {args.max_tokens} tokens): {truncated}/{len(gen)}", flush=True)

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()

    def score(salvage: bool):
        q = {i: parse_query(raw[i], salvage=salvage) for i in need}
        valid = [(i, s) for i, s in q.items() if s]
        qemb = {}
        for s in range(0, len(valid), 64):
            ch = valid[s:s + 64]
            for (i, _), e in zip(ch, client.embed([query_input(t) for _, t in ch])):
                qemb[i] = np.asarray(e, np.float32)

        nd, r5, r10 = defaultdict(list), defaultdict(list), defaultdict(list)
        qlen, parse_ok = defaultdict(list), defaultdict(list)
        for _, r in sample.iterrows():
            it, imp = r["_intent"], r["_imp"]
            g = r["reward_model"]["ground_truth"]
            g = json.loads(g) if isinstance(g, str) else g
            ids, emb = cache.get([str(x) for x in g["candidate_items"]])
            t = set(str(x) for x in g["target_items"]) & set(ids)
            if not ids or not t:
                continue
            parse_ok[it].append(1.0 if q[imp] else 0.0)
            if not q[imp] or imp not in qemb:
                nd[it].append(0.0); r5[it].append(0.0); r10[it].append(0.0)
                continue
            sc = emb @ qemb[imp]
            ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
            nd[it].append(ndcg(ranked, t, 10))
            r5[it].append(recall(ranked, t, 5))
            r10[it].append(recall(ranked, t, 10))
            qlen[it].append(len(q[imp].split()))

        macro, nat_num, nat_den = [], 0.0, 0
        rows = {}
        for it in INTENTS:
            if not nd[it]:
                continue
            m = float(np.mean(nd[it]))
            macro.append(m)
            nat_num += m * true_freq[it]; nat_den += true_freq[it]
            rows[it] = dict(ndcg=m, r5=float(np.mean(r5[it])), r10=float(np.mean(r10[it])),
                            parse=float(np.mean(parse_ok[it])),
                            qlen=float(np.mean(qlen[it])) if qlen[it] else 0.0, n=len(nd[it]))
        return rows, float(np.mean(macro)), nat_num / nat_den

    S, s_macro, s_nat = score(salvage=False)
    V, v_macro, v_nat = score(salvage=True)

    label = args.label or Path(args.checkpoint).parts[-3]
    lines = [f"# MIND single-query under the PER-INTENT protocol — {label}", "",
             f"- Checkpoint: `{args.checkpoint}`",
             f"- {args.per_intent}/intent balanced sample (seed 42, identical draw to "
             f"`eval_candidate_aware_testset.py`), greedy, dense retrieval",
             "- ONE query per impression from the single-query policy, scored against **each "
             "intent's own** targets and candidate pool",
             f"- greedy, max_tokens={args.max_tokens} (= training max_response_length); "
             f"{truncated}/{len(gen)} generations hit the cap",
             "- `strict` = training reward's parser (unclosed `<answer>` scores 0); `salvaged` = "
             "query text recovered from truncated generations", "",
             "| intent | NDCG@10 strict | NDCG@10 salvaged | Recall@5 | Recall@10 | parse | qlen | n |",
             "|---|---|---|---|---|---|---|---|"]
    for it in INTENTS:
        if it not in S:
            continue
        a, b = S[it], V[it]
        lines.append(f"| {it} | {a['ndcg']:.4f} | {b['ndcg']:.4f} | {a['r5']:.4f} | "
                     f"{a['r10']:.4f} | {a['parse']:.3f} | {a['qlen']:.0f} | {a['n']} |")
    lines += [f"| **MACRO (bal)** | **{s_macro:.4f}** | {v_macro:.4f} | | | | | |",
              f"| **NDCG (nat-freq wtd)** | **{s_nat:.4f}** | {v_nat:.4f} | | | | | |", ""]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
