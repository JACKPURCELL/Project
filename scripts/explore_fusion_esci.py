"""ESCI: fuse the generated description with the shopper's raw search query at retrieval time.

Motivation. On ESCI the raw query is not a weak floor, it is nearly the ceiling for Exact (`0.5272`
vs our trained `0.5287`) and for Substitute (`0.1463` vs `0.1455`). The report already concludes that
rewriting an already-good query mostly destroys information. But the raw query never goes away — it is
the model's own input — so at retrieval time we do not have to choose. This scores every candidate
against both vectors and sweeps the mixture.

Prompts are untouched: this changes only how the two embeddings are combined after generation.

Zero-shot by default, per the instruction to establish the effect before spending any training on it.
`--checkpoint` can point at a trained policy to check the effect composes, but the headline runs the
base model.

Endpoints are the controls: `alpha=1.0` is generation alone (should reproduce the per-intent
zero-shot row) and `alpha=0.0` is the raw query alone (should reproduce the raw-query row). If those
two do not land on the published numbers, distrust everything between them.
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from esci_qwen_embedding import CatalogEmbeddings, EmbeddingClient, query_input
from fusion_lab import holdout_gain, render, sweep_fusion, unit

INTENTS = ["exact", "substitute", "complement"]


def parse_query(text: str, mx: int = 220) -> str:
    import re
    raw = text or ""
    s = raw.find("<answer>")
    if s < 0:
        m = re.search(r'\{"query"\s*:\s*"(.*?)"', raw, re.S)
        v = m.group(1) if m else ""
    else:
        s += len("<answer>")
        e = raw.find("</answer>", s)
        b = raw[s:] if e < 0 else raw[s:e]
        try:
            v = json.loads(b.strip()).get("query", "")
        except Exception:  # noqa: BLE001
            m = re.search(r'"query"\s*:\s*"(.*?)"', b, re.S)
            v = m.group(1) if m else ""
    if not isinstance(v, str):
        return ""
    w = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", v)
    return " ".join(w[:mx]) if len(w) > mx else v.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--test-glob", default="data/processed/esci_multi_intent/test-*.parquet")
    ap.add_argument("--per-intent", type=int, default=400)
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    ap.add_argument("--cache", default="reports/fusion/esci_queries.jsonl",
                    help="generated queries; reused if present so sweeps need no GPU")
    ap.add_argument("--label", default="ESCI zero-shot")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(args.test_glob))], ignore_index=True)
    df["_intent"] = df["extra_info"].map(lambda v: v["intent"])
    df["_qid"] = df["extra_info"].map(lambda v: v["query_id"])
    # Same draw as eval_esci_multi_intent.py: all three intents share one query set.
    rng = np.random.default_rng(42)
    qids = np.asarray(sorted(df["_qid"].unique()))
    pick = set(rng.choice(qids, size=min(args.per_intent, len(qids)), replace=False).tolist())
    sample = df[df["_qid"].isin(pick)].reset_index(drop=True)
    print(f"sampled {len(sample)} rows over {len(pick)} queries: {Counter(sample['_intent'])}", flush=True)

    cache = Path(args.cache)
    if cache.exists():
        gen = [json.loads(l)["q"] for l in cache.read_text().splitlines() if l.strip()]
        if len(gen) != len(sample):
            raise SystemExit(f"cache has {len(gen)} rows, sample has {len(sample)}; delete {cache}")
        print(f"loaded {len(gen)} cached queries from {cache}", flush=True)
    else:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(args.checkpoint)
        prompts = [tok.apply_chat_template([dict(m) for m in r["prompt"]], tokenize=False,
                                           add_generation_prompt=True)
                   for _, r in sample.iterrows()]
        llm = LLM(model=args.checkpoint, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
                  max_model_len=1536, enforce_eager=True, tensor_parallel_size=1)
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=384))
        del llm
        gen = [parse_query(o.outputs[0].text) for o in outs]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("\n".join(json.dumps({"q": q}) for q in gen) + "\n")
        print(f"wrote {cache}", flush=True)

    raw = [json.loads(r["reward_model"]["ground_truth"])["query"] for _, r in sample.iterrows()]
    catalog = CatalogEmbeddings()
    client = EmbeddingClient()
    # Already unit-norm on disk (verified: min=max=1.00000), and it is a 2.1 GB memmap, so
    # re-normalizing would only buy a full in-RAM copy. Query vectors still get normalized, which is
    # what makes the dot product a cosine and the alpha blend a mixture of comparable quantities.
    emb = catalog.embeddings

    def embed_all(texts):
        uniq = sorted({t for t in texts if t})
        vec = {}
        for s in range(0, len(uniq), 64):
            ch = uniq[s:s + 64]
            for t, e in zip(ch, client.embed([query_input(t) for t in ch])):
                vec[t] = unit(np.asarray(e, dtype=np.float32))
        return vec

    print("embedding generated + raw queries...", flush=True)
    v_gen, v_raw = embed_all(gen), embed_all(raw)

    per_intent, hold = {}, {}
    for it in INTENTS:
        rows = []
        for i, (_, r) in enumerate(sample.iterrows()):
            if r["_intent"] != it:
                continue
            gt = json.loads(r["reward_model"]["ground_truth"])
            pos = catalog.rows_for(gt["positives"])
            if pos.size == 0:
                continue
            g = v_gen.get(gen[i])
            x = v_raw.get(raw[i])
            if x is None:
                continue
            # A generation that failed to parse contributes a zero vector, i.e. it adds nothing to
            # the blend rather than silently dropping the row from one variant but not another.
            sim_gen = emb @ g if g is not None else np.zeros(len(emb), dtype=np.float32)
            rows.append(dict(sim_gen=sim_gen, sim_aux=emb @ x, pos=pos))
        per_intent[it] = sweep_fusion(rows)
        hold[it] = holdout_gain(rows)
        print(f"  {it}: {per_intent[it]}", flush=True)

    note = ("`alpha=1.0` is the generated description alone; `alpha=0.0` is the raw search query alone. "
            "Both endpoints are controls and should reproduce the published rows.")
    lines = [f"# ESCI retrieval fusion — {args.label}", "",
             f"- Checkpoint: `{args.checkpoint}` (zero-shot unless stated)",
             f"- {len(pick)} test queries x {len(INTENTS)} intents, full {len(emb):,}-product catalog, NDCG@10",
             "- Generation prompts unchanged; fusion happens after generation, at scoring time.", ""]
    lines += render("NDCG@10 by fusion variant", per_intent, note)
    lines += ["### Held-out variant selection", "",
              "The `best` column above is chosen on the same rows it is measured on, which overstates",
              "the gain. Here the variant is chosen on one half and scored on the other (2-fold, then",
              "averaged). `gen only` and `aux only` need no tuning, so they are unaffected and act as",
              "the reference points.", "",
              "| intent | gen only (a=1) | aux only (a=0) | held-out fusion | vs gen | picked |",
              "|---|---|---|---|---|---|"]
    for it, h in hold.items():
        g0, x0 = per_intent[it]["alpha=1.0"], per_intent[it]["alpha=0.0"]
        lines.append(f"| {it} | {g0:.4f} | {x0:.4f} | **{h['holdout']:.4f}** | "
                     f"{h['holdout'] - g0:+.4f} | {'/'.join(h['picked'])} |")
    mg = float(np.mean([per_intent[i]["alpha=1.0"] for i in hold]))
    mh = float(np.mean([hold[i]["holdout"] for i in hold]))
    lines.append(f"| **MACRO** | {mg:.4f} | "
                 f"{float(np.mean([per_intent[i]['alpha=0.0'] for i in hold])):.4f} | "
                 f"**{mh:.4f}** | {mh - mg:+.4f} | |")
    lines.append("")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
