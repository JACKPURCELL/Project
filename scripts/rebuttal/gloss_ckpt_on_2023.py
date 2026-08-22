"""GLoSS's released 2014-trained checkpoint, applied to our 2023 Beauty rows.

Their adapter was SFT'd to name items from the 2014 catalogue (12,094 titles). Only 8.2% of those
titles exist verbatim in our 2023 pool of 43,982, so this measures how much a memorisation-based policy
retains when the catalogue changes, not how strong their method is on 2023. It is labelled that way
wherever it appears. The counterpart for our own policy is already measured: Beauty-trained, applied
with no retraining, is +0.0061*** on Video Games, +0.0156*** on Clothing and +0.0147*** on Sports.

Their prompt template is taken verbatim from their `src/make_hfdataset.py` rather than paraphrased, so
the model sees the format it was trained on. Their generation settings are theirs too: 5 beams, 5
returned sequences, 50 new tokens, left truncation at 1024. Retrieval is ours: same index, same rows,
same held-out targets as every other arm in the table.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys

import numpy as np
import pandas as pd

sys.path[:0] = ["/home/ubuntu/Project/src", "/home/ubuntu/Project/scripts/rebuttal"]
ROOT = "/home/ubuntu/Project"

PROMPT = (
    "Below is a customer's purchase history on Amazon, listed in chronological order (earliest to latest). \n"
    "Each item is represented by the following format: Title: <item title> \n"
    "Based on this history, predict **only one** item the customer is most likely to purchase next in the same format.\n\n"
    "### Purchase history:\n"
    "{}\n\n"
    "### Next item:\n"
    "{}"
)


def norm(s):
    s = html.unescape(str(s or "")).strip()
    s = re.sub(r"^Title:\s*", "", s, flags=re.I)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="amazon")
    ap.add_argument("--index-prefix", default=None)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--n-rows", type=int, default=2048)
    ap.add_argument("--num-beams", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    ipfx = a.index_prefix or a.prefix

    from category_fusion_eval import load_rows
    df = load_rows(a.prefix, a.n_rows, 0)
    gts = [json.loads(x["ground_truth"]) for x in df["reward_model"]]
    users = [str(e["user_id"]) for e in df["extra_info"]]
    base_pfx = a.prefix.replace("_all", "")
    meta = pd.read_parquet(f"{ROOT}/data/processed/{base_pfx}_item_meta.parquet").set_index("item_id")
    title = meta["title"].astype(str).to_dict()
    inter = pd.read_parquet(f"{ROOT}/data/processed/{base_pfx}_interactions.parquet")
    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort")
    hist = inter.groupby("user_id")["item_id"].apply(lambda s: [str(x) for x in s]).to_dict()

    prompts, keep = [], []
    for i in range(len(df)):
        tgt = str(gts[i].get("target_item"))
        h = [x for x in hist.get(users[i], []) if x != tgt]
        if not h:
            continue
        lines = "\n".join(f"Title: {title.get(x, '')}" for x in h)
        prompts.append(PROMPT.format(lines, ""))
        keep.append(i)
    print(f"{len(prompts):,} prompts (median history {np.median([len(hist.get(users[i],[])) for i in keep]):.0f})",
          flush=True)

    import torch
    # peft's LoRA dispatcher calls is_torchao_available(), which raises rather than returning False when
    # torchao is older than 0.16 (0.9.0 here). Upgrading torchao risks the vllm/verl install this whole
    # project runs on, and the adapter needs no torchao path, so the probe is stubbed out locally.
    import peft.import_utils as _pu
    _pu.is_torchao_available = lambda *_a, **_k: False
    import peft.tuners.lora.torchao as _lt
    _lt.is_torchao_available = lambda *_a, **_k: False
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    tok.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.base, device_map="auto")
    model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    outs = []
    for b in range(0, len(prompts), a.batch_size):
        batch = prompts[b:b + a.batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=1024 - a.max_new_tokens).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, num_beams=a.num_beams, num_return_sequences=a.num_beams,
                               max_new_tokens=a.max_new_tokens, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        gen = g[:, enc["input_ids"].shape[1]:]
        txt = tok.batch_decode(gen, skip_special_tokens=True)
        for j in range(len(batch)):
            outs.append([txt[j * a.num_beams + k].strip() for k in range(a.num_beams)])
        if (b // a.batch_size) % 10 == 0:
            print(f"  generated {min(b+a.batch_size, len(prompts))}/{len(prompts)}", flush=True)
    del model
    torch.cuda.empty_cache()

    idx = f"{ROOT}/data/processed/{ipfx}_qwen3_embedding_4b"
    ids = np.load(f"{idx}/item_ids.npy", allow_pickle=False).astype(str).tolist()
    pos = {x: j for j, x in enumerate(ids)}
    E = np.asarray(np.load(f"{idx}/item_embeddings.npy", mmap_mode="r"), dtype=np.float32)
    cat = {norm(title.get(x, "")) for x in ids}
    from amazon_qwen_embedding import EmbeddingClient, query_input
    cli = EmbeddingClient()

    flat = [re.sub(r"^Title:\s*", "", q, flags=re.I).strip() for v in outs for q in v]
    named = float(np.mean([norm(q) in cat for q in flat]))
    hit_tgt = float(np.mean([any(norm(q) == norm(title.get(str(gts[i].get("target_item")), ""))
                                 for q in outs[j])
                             for j, i in enumerate(keep)]))
    print(f"\n输出是 2023 目录里真实标题的比例: {named:.4f}")
    print(f"逐字点中留出目标的比例:           {hit_tgt:.4f}", flush=True)

    live = [i for i, q in enumerate(flat) if q]
    Q = np.concatenate([cli.embed([query_input(flat[i]) for i in live[b:b + 128]])
                        for b in range(0, len(live), 128)]).astype(np.float32)
    vec = {i: Q[j] for j, i in enumerate(live)}
    K = a.num_beams
    rows = []
    for j, i in enumerate(keep):
        ti = pos.get(str(gts[i].get("target_item")))
        if ti is None:
            continue
        vs = [vec[j * K + k] for k in range(K) if (j * K + k) in vec]
        if not vs:
            continue
        Z = E @ np.asarray(vs).T
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
        s = Z.max(1)
        rows.append({"key": df["key"].iloc[i], "rank": 1 + int(np.count_nonzero(s > s[ti]))})
    R = pd.DataFrame(rows)
    R.to_parquet(f"{ROOT}/results/rebuttal/gloss_ckpt__{a.label}.parquet", index=False)
    v = R["rank"].values
    print(f"\nn={len(R)}  池 {len(ids):,}（全库精确名次）")
    print(f"  R@5 {np.mean(v<=5):.4f}  N@5 {np.mean([1/math.log2(x+1) if x<=5 else 0 for x in v]):.4f}  "
          f"R@10 {np.mean(v<=10):.4f}  R@100 {np.mean(v<=100):.4f}  中位名次 {np.median(v):.0f}  MRR {np.mean(1/v):.4f}")


if __name__ == "__main__":
    main()
