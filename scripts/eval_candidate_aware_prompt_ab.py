"""Zero-training prompt A/B on the natural-distribution val sample.

Variant OLD = prompt exactly as baked into the parquet (user-profile voice,
"This user may be interested in coverage of..." example).

Variant NEW = same evidence, but the [RETRIEVAL DESCRIPTION REQUIREMENTS] block is
rewritten to (a) forbid the user-profile voice and demand direct news-content
phrasing, and (b) require explicit coverage of every distinct fitting candidate
story for multi-target rows while forbidding padding on single-target rows.

Both variants are generated greedily from the same checkpoint in one vLLM load and
scored with dense retrieval (BM25 hybrid was shown to add nothing on 256/intent).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from mind_qwen_embedding import EmbeddingClient, NewsEmbeddingCache, query_input

INTENTS = ["personalized", "exploratory", "trending", "zeitgeist"]

OLD_REQ_MARKER = "[RETRIEVAL DESCRIPTION REQUIREMENTS]"
OUTPUT_MARKER = "[OUTPUT]"

NEW_REQ_BLOCK = """[RETRIEVAL DESCRIPTION REQUIREMENTS]
- Write one coherent natural-language description of the news content to retrieve, normally 100-200 tokens and never more than 220 tokens.
- Write it the way a news headline or article summary reads: name the actual topics, events, people, places, and organizations to look for. Do NOT describe the reader and do NOT open with phrases like "This user may be interested in" or "The user has shown interest in".
- If several distinct candidate stories fit this intent, name each of them concretely so all of them can be retrieved. If only one clearly fits, describe that single story in depth. Never add unrelated topics just to cover more ground.
- Ground every topic in the candidates, history, session, or dynamic context. Do not infer abstract personality traits and do not summarize the whole candidate list.
- Do not output candidate numbers, candidate ids, rankings, scores, percentages, bullet lists, Boolean syntax, explanations, rationales, or unsupported facts.

"""


def rewrite_user(content: str) -> str:
    i = content.find(OLD_REQ_MARKER)
    j = content.find(OUTPUT_MARKER)
    if i < 0 or j < 0 or j < i:
        return content  # leave unchanged if structure unexpected
    return content[:i] + NEW_REQ_BLOCK + content[j:]


def parse_query(text: str, max_tokens: int = 220) -> str:
    raw = text or ""
    start = raw.find("<answer>")
    if start < 0:
        return ""
    start += len("<answer>")
    end = raw.find("</answer>", start)
    body = raw[start:] if end < 0 else raw[start:end]
    try:
        obj = json.loads(body.strip())
    except Exception:  # noqa: BLE001
        return ""
    if not isinstance(obj, dict):
        return ""
    value = obj.get("query")
    if not isinstance(value, str) or not value.strip():
        return ""
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", value)
    if len(words) > max_tokens:
        return " ".join(words[:max_tokens])
    return value.strip()


def ndcg(ranked: list[str], targets: set[str], k: int = 10) -> float:
    if not targets:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r, n in enumerate(ranked[:k], 1) if n in targets)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(targets), k) + 1))
    return dcg / idcg if idcg else 0.0


def recall(ranked: list[str], targets: set[str], k: int) -> float:
    return len(set(ranked[:k]) & targets) / len(targets) if targets else 0.0


def sample_balanced(val_paths, per_intent, seed=42):
    df = pd.concat([pd.read_parquet(p) for p in val_paths], ignore_index=True)

    def intent_of(rm):
        gt = rm["ground_truth"] if isinstance(rm, dict) else rm
        g = json.loads(gt) if isinstance(gt, str) else gt
        return g["intent"]

    df["_intent"] = df["reward_model"].map(intent_of)
    rng = np.random.default_rng(seed)
    picks = []
    for it in INTENTS:
        sub = df[df["_intent"] == it]
        n = min(per_intent, len(sub))
        idx = rng.choice(sub.index.to_numpy(), size=n, replace=False)
        picks.append(df.loc[idx])
    return pd.concat(picks, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val-glob", default="data/processed/mind_candidate_aware_intent_next1/val-*.parquet")
    ap.add_argument("--per-intent", type=int, default=256)
    ap.add_argument("--out", default="reports/mind_candidate_aware_prompt_ab.md")
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    args = ap.parse_args()

    val_paths = sorted(str(p) for p in Path().glob(args.val_glob))
    sample = sample_balanced(val_paths, args.per_intent)
    print(f"sampled {len(sample)} rows: {Counter(sample['_intent'])}")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.checkpoint)

    def render(msgs):
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    old_prompts, new_prompts = [], []
    for _, r in sample.iterrows():
        msgs = [dict(m) for m in r["prompt"]]
        old_prompts.append(render(msgs))
        new_msgs = [dict(m) for m in msgs]
        for m in new_msgs:
            if m["role"] == "user":
                m["content"] = rewrite_user(m["content"])
        new_prompts.append(render(new_msgs))

    llm = LLM(
        model=args.checkpoint,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=9600,
        enforce_eager=True,
        tensor_parallel_size=1,
    )
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384)
    all_prompts = old_prompts + new_prompts
    gen = llm.generate(all_prompts, sp)
    n = len(old_prompts)
    old_q = [parse_query(g.outputs[0].text) for g in gen[:n]]
    new_q = [parse_query(g.outputs[0].text) for g in gen[n:]]
    del llm

    cache = NewsEmbeddingCache()
    client = EmbeddingClient()

    def embed_all(qs):
        valid = [(i, q) for i, q in enumerate(qs) if q]
        out = {}
        B = 64
        for s in range(0, len(valid), B):
            chunk = valid[s : s + B]
            embs = client.embed([query_input(q) for _, q in chunk])
            for (i, _), e in zip(chunk, embs):
                out[i] = e.astype(np.float32)
        return out

    old_emb = embed_all(old_q)
    new_emb = embed_all(new_q)

    def score(qs, qemb):
        nd = defaultdict(list)
        r5 = defaultdict(list)
        qlen = defaultdict(list)
        pf = Counter()
        nd_multi = defaultdict(list)
        for i, (_, r) in enumerate(sample.iterrows()):
            it = r["_intent"]
            gt = r["reward_model"]["ground_truth"]
            g = json.loads(gt) if isinstance(gt, str) else gt
            cand = [str(x) for x in g["candidate_items"]]
            targets = set(str(x) for x in g["target_items"])
            ids, emb = cache.get(cand)
            t = targets & set(ids)
            if not ids or not t:
                continue
            if not qs[i] or i not in qemb:
                pf[it] += 1
                nd[it].append(0.0)
                r5[it].append(0.0)
                if len(t) >= 2:
                    nd_multi[it].append(0.0)
                continue
            sc = emb @ qemb[i]
            ranked = [ids[j] for j in np.argsort(-sc, kind="mergesort")]
            v = ndcg(ranked, t, 10)
            nd[it].append(v)
            r5[it].append(recall(ranked, t, 5))
            qlen[it].append(len(qs[i].split()))
            if len(t) >= 2:
                nd_multi[it].append(v)
        return nd, r5, qlen, pf, nd_multi

    old_nd, old_r5, old_len, old_pf, old_multi = score(old_q, old_emb)
    new_nd, new_r5, new_len, new_pf, new_multi = score(new_q, new_emb)

    def macro(d):
        return np.mean([np.mean(d[it]) for it in INTENTS])

    lines = []
    def w(s=""):
        lines.append(s)

    w("# Prompt A/B — user-profile voice vs direct news-content voice")
    w()
    w(f"- Checkpoint: `{args.checkpoint}`")
    w(f"- {len(sample)} rows ({args.per_intent}/intent, natural distribution), greedy, dense retrieval")
    w("- OLD = parquet prompt as-is. NEW = requirements block rewritten (no \"This user...\" voice, explicit multi-target coverage).")
    w()
    w("## NDCG@10 (all rows)")
    w()
    w("| intent | OLD | NEW | delta |")
    w("|---|---|---|---|")
    for it in INTENTS:
        o, nn = np.mean(old_nd[it]), np.mean(new_nd[it])
        w(f"| {it} | {o:.4f} | {nn:.4f} | {nn-o:+.4f} |")
    w(f"| **MACRO** | {macro(old_nd):.4f} | {macro(new_nd):.4f} | {macro(new_nd)-macro(old_nd):+.4f} |")
    w()
    w("## NDCG@10 (multi-target rows only — the coverage hypothesis)")
    w()
    w("| intent | n | OLD | NEW | delta |")
    w("|---|---|---|---|---|")
    for it in INTENTS:
        if old_multi[it]:
            o, nn = np.mean(old_multi[it]), np.mean(new_multi[it])
            w(f"| {it} | {len(old_multi[it])} | {o:.4f} | {nn:.4f} | {nn-o:+.4f} |")
    all_o = [x for it in INTENTS for x in old_multi[it]]
    all_n = [x for it in INTENTS for x in new_multi[it]]
    if all_o:
        w(f"| **ALL** | {len(all_o)} | {np.mean(all_o):.4f} | {np.mean(all_n):.4f} | {np.mean(all_n)-np.mean(all_o):+.4f} |")
    w()
    w("## Recall@5 and query length")
    w()
    w("| intent | R@5 old | R@5 new | qlen old | qlen new | parse-fail old/new |")
    w("|---|---|---|---|---|---|")
    for it in INTENTS:
        w(f"| {it} | {np.mean(old_r5[it]):.4f} | {np.mean(new_r5[it]):.4f} | "
          f"{np.mean(old_len[it]) if old_len[it] else 0:.0f} | {np.mean(new_len[it]) if new_len[it] else 0:.0f} | "
          f"{old_pf[it]}/{new_pf[it]} |")
    w()

    Path(args.out).write_text("\n".join(lines))
    result = {
        "old_macro_ndcg": float(macro(old_nd)),
        "new_macro_ndcg": float(macro(new_nd)),
        "old_by_intent": {it: float(np.mean(old_nd[it])) for it in INTENTS},
        "new_by_intent": {it: float(np.mean(new_nd[it])) for it in INTENTS},
        "multi_old": float(np.mean(all_o)) if all_o else None,
        "multi_new": float(np.mean(all_n)) if all_n else None,
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(result, indent=2))
    # dump a few example new queries per intent
    ex = defaultdict(list)
    for i, (_, r) in enumerate(sample.iterrows()):
        it = r["_intent"]
        if len(ex[it]) < 2 and new_q[i]:
            ex[it].append(new_q[i])
    with open(Path(args.out).with_suffix(".examples.txt"), "w") as f:
        for it in INTENTS:
            f.write(f"=== {it} (NEW prompt) ===\n")
            for q in ex[it]:
                f.write(q + "\n\n")
    print("\n".join(lines))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
