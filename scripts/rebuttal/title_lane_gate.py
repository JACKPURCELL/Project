"""Gate for the point-at lane: does the SFT'd policy actually name catalogue items, and does adding
it to the slate beat the descriptive policy alone? Nothing downstream should run if it does not.

Four slates on identical rows, all with already-purchased items masked before ranking:
  desc     the current descriptive policy, four intent lanes            (what we report today)
  title    the SFT'd naming policy, four intent lanes
  both     eight lanes fused together
  both+LIS nine lanes, adding Last Item Search, whose query is free

Also reports the two quantities that say whether the naming mechanism transferred at all: how often a
generated string is an exact catalogue title, and how often it is exactly the held-out target's title
(GLoSS-8B reaches 5.79% on this dataset and converts it into 0.9923 Recall@5 on those users).
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]


def norm(s: str) -> str:
    s = html.unescape(str(s or ""))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse(t: str) -> str:
    m = re.search(r"<answer>(.*?)</answer>", t or "", re.S)
    blob = m.group(1) if m else (t or "")
    m2 = re.search(r"\{.*\}", blob, re.S)
    if not m2:
        return ""
    try:
        q = json.loads(m2.group(0)).get("query", "")
    except Exception:  # noqa: BLE001
        m3 = re.search(r'"query"\s*:\s*"(.*?)"', blob, re.S)
        q = m3.group(1) if m3 else ""
    return " ".join(str(q).split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--index-prefix", default=None)
    ap.add_argument("--title-model", required=True)
    ap.add_argument("--desc-model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-rows", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--title-index-prefix", default=None,
                    help="optional second index whose documents are 'Title: <title>' only, which is "
                         "GLoSS's document field. Scores the naming lanes against both indexes, so "
                         "the choice of retrieval target per lane is decided by measurement rather "
                         "than assumed. Descriptive lanes always use the main index, whose documents "
                         "are what their prompt was written against.")
    a = ap.parse_args()
    ipfx = a.index_prefix or a.prefix
    base = a.prefix.replace("_all", "")

    from category_fusion_eval import context_of, load_rows
    import amazon_multi_intent_prompt as DESC
    import title_lane_prompt as TITLE
    df = load_rows(a.prefix, a.n_rows, 0)
    ctxs = [context_of(list(df["prompt"].iloc[i])[-1]["content"]) for i in range(len(df))]
    # each policy sees the prompt it was trained on; the context blocks are identical between them
    MSGS = {"desc": [DESC.build_messages(intent=it, **c) for c in ctxs for it in INTENTS],
            "title": [TITLE.build_messages(intent=it, **c) for c in ctxs for it in INTENTS]}

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    outs = {}
    for tag, ckpt in (("title", a.title_model), ("desc", a.desc_model)):
        tok = AutoTokenizer.from_pretrained(ckpt)
        llm = LLM(model=ckpt, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
                  max_model_len=4096, enforce_eager=True, seed=0)
        gen = llm.generate([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                            for m in MSGS[tag]], SamplingParams(temperature=0.0, max_tokens=400))
        del llm
        qs = [parse(g.outputs[0].text) for g in gen]
        outs[tag] = [qs[i * len(INTENTS):(i + 1) * len(INTENTS)] for i in range(len(df))]
        print(f"{tag}: parse {np.mean([bool(q) for q in qs]):.3f}", flush=True)

    meta = pd.read_parquet(ROOT / f"data/processed/{base}_item_meta.parquet").set_index("item_id")
    title = meta["title"].astype(str).to_dict()
    cat_titles = {norm(t) for t in title.values() if t}
    gts = [json.loads(x["ground_truth"]) for x in df["reward_model"]]
    tgt_title = [norm(title.get(str(g.get("target_item")), "")) for g in gts]
    flatq = [q for v in outs["title"] for q in v]
    print(f"naming rate (exact catalogue title): {np.mean([norm(q) in cat_titles for q in flatq]):.4f}", flush=True)
    print(f"point-at rate (names the held-out target): "
          f"{np.mean([any(norm(q) == tgt_title[i] for q in outs['title'][i]) for i in range(len(df))]):.4f}",
          flush=True)

    idx = ROOT / f"data/processed/{ipfx}_qwen3_embedding_4b"
    ids = np.load(idx / "item_ids.npy", allow_pickle=False).tolist()
    pos = {str(x): j for j, x in enumerate(ids)}
    D = np.asarray(np.load(idx / "item_embeddings.npy", mmap_mode="r"), dtype=np.float32)
    inter = pd.read_parquet(ROOT / f"data/processed/{base}_interactions.parquet")
    inter = inter.sort_values(["user_id", "timestamp"], kind="mergesort")
    hist = inter.groupby("user_id")["item_id"].apply(list).to_dict()

    from amazon_qwen_embedding import EmbeddingClient, query_input
    import fusion as F
    cli = EmbeddingClient()

    lanes: dict[int, dict[str, list]] = {}
    seen: dict[int, set] = {}
    lis_q = []
    for i in range(len(df)):
        u = str(df["extra_info"].iloc[i]["user_id"])
        t = str(gts[i].get("target_item"))
        h = [str(x) for x in hist.get(u, []) if str(x) != t]
        seen[i] = {pos[x] for x in h if x in pos}
        lis_q.append(title.get(h[-1], "") if h else "")

    D2 = pos2 = None
    if a.title_index_prefix:
        i2 = ROOT / f"data/processed/{a.title_index_prefix}_qwen3_embedding_4b"
        ids2 = np.load(i2 / "item_ids.npy", allow_pickle=False).tolist()
        pos2 = {str(x): j for j, x in enumerate(ids2)}
        D2 = np.asarray(np.load(i2 / "item_embeddings.npy", mmap_mode="r"), dtype=np.float32)
        print(f"second (title-only) index {D2.shape}", flush=True)

    def rank(queries, mask_idx, M=None):
        live = [q for q in queries if q]
        if not live:
            return []
        qe = np.asarray(cli.embed([query_input(q) for q in live]), dtype=np.float32)
        S = qe @ (D if M is None else M).T
        out = []
        for j in range(S.shape[0]):
            s = S[j].copy()
            if mask_idx:
                s[list(mask_idx)] = -1e9
            part = np.argpartition(-s, 1000)[:1000]
            o = part[np.argsort(-s[part])]
            out.append((o, s[o]))
        return out

    rows = []
    for i in range(len(df)):
        ti = pos.get(str(gts[i].get("target_item")))
        if ti is None:
            continue
        L = {"desc": rank(outs["desc"][i], seen[i]), "title": rank(outs["title"][i], seen[i]),
             "lis": rank([lis_q[i]], seen[i])}
        if D2 is not None:
            ti2 = pos2.get(str(gts[i].get("target_item")))
            seen2 = {pos2[x] for x in [str(y) for y in hist.get(str(df["extra_info"].iloc[i]["user_id"]), [])]
                     if x in pos2 and pos2[x] != ti2}
            L["title_ti"] = rank(outs["title"][i], seen2, D2)
        r = {"i": i}
        for name, ls in (("desc", L["desc"]), ("title", L["title"]),
                         ("both", L["desc"] + L["title"]),
                         ("both_lis", L["desc"] + L["title"] + L["lis"]),
                         ("lis", L["lis"]),
                         ("title_titleidx", L.get("title_ti", []))):
            if not ls:
                r[f"{name}_rank"] = 0
                continue
            f = F.fuse([(o, s) for o, s in ls], "zmax", 1000)
            f = np.asarray(f[0] if isinstance(f, tuple) else f)
            target = pos2.get(str(gts[i].get("target_item"))) if name == "title_titleidx" else ti
            h = np.where(f == target)[0] if target is not None else np.array([])
            r[f"{name}_rank"] = int(h[0]) + 1 if h.size else 0
        rows.append(r)
        if (i + 1) % 256 == 0:
            print(f"  scored {i+1}/{len(df)}", flush=True)
    R = pd.DataFrame(rows)
    R.to_parquet(ROOT / f"results/rebuttal/title_gate__{a.label}.parquet", index=False)

    def m(col, k, ndcg=False):
        v = R[col]
        if ndcg:
            return float(np.mean([1 / math.log2(x + 1) if x and x <= k else 0.0 for x in v]))
        return float(np.mean([bool(x) and x <= k for x in v]))

    print(f"\nn={len(R)}")
    for name in ("desc", "title", "lis", "both", "both_lis", "title_titleidx"):
        if f"{name}_rank" not in R:
            continue
        print(f"  {name:9s} R@5 {m(name+'_rank',5):.4f}  N@5 {m(name+'_rank',5,True):.4f}  "
              f"R@10 {m(name+'_rank',10):.4f}  N@10 {m(name+'_rank',10,True):.4f}")
    d5, b5 = m("desc_rank", 5), m("both_rank", 5)
    print(f"\nboth − desc at R@5: {b5-d5:+.4f}")
    if b5 > d5 or m("title_rank", 5) > d5:
        print("GATE PASS — the naming lanes add over the descriptive policy; GRPO is worth the run.")
    else:
        print("GATE FAIL — naming adds nothing here; stop and rethink the target format.")


if __name__ == "__main__":
    main()
