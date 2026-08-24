"""G2 — does the decomposition gain survive a retriever the policy never trained against?

No retraining. The queries INTENT-Q already generated are re-encoded by a different sentence
encoder, the Beauty catalogue is re-indexed with the same encoder, and the A1 protocol is re-run.
If the gain holds, it comes from intent decomposition rather than from having overfitted the
geometry of Qwen3-Embedding-4B; if it vanishes, that belongs in Limitations.

The item id ordering is inherited from `item_ids.npy`, so every downstream index (top-k positions,
target lookups) means the same thing as in the Qwen artefacts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as C
import fusion as F

OUT = F.ROOT / "results/rebuttal/G2_cross_retriever"

# name -> (hf id, pooling, query prefix, document prefix)
ENCODERS = {
    "bge-base-en-v1.5": ("BAAI/bge-base-en-v1.5", "cls",
                         "Represent this sentence for searching relevant passages: ", ""),
    "e5-large-v2": ("intfloat/e5-large-v2", "mean", "query: ", "passage: "),
    # BLAIR is the interesting third case: not another general-purpose encoder but a
    # domain-specialised one, pretrained to align review language with Amazon item metadata. Its
    # bias runs *against* our queries, which are written in listing register — measured on
    # Amazon-C4, review-style text keeps 93% of the raw query's NDCG@100 under BLAIR and only 43%
    # under Qwen3-Embedding-4B. If the decomposition margin survives an encoder whose geometry is
    # tilted this differently, "not an artefact of Qwen's geometry" stops being a two-encoder claim.
    # CLS pooling, L2 normalisation, no query/document prefixes — straight from the model card.
    "blair-roberta-large": ("hyp1231/blair-roberta-large", "cls", "", ""),
}
ARMS = ["concat", "single_trained", "intentq", "intentq_t08", "base_perintent"]


def encode(model, tok, texts: list[str], pooling: str, prefix: str, bs: int = 256,
           max_len: int = 320) -> np.ndarray:
    out = []
    for s in range(0, len(texts), bs):
        batch = [prefix + t for t in texts[s:s + bs]]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to(model.device)
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        if pooling == "cls":
            v = h[:, 0]
        else:
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        v = torch.nn.functional.normalize(v.float(), dim=-1)
        out.append(v.cpu().numpy().astype(np.float32))
        if (s // bs) % 20 == 0:
            print(f"    {s + len(batch):,}/{len(texts):,}", flush=True)
    return np.concatenate(out) if out else np.zeros((0, 768), dtype=np.float32)


def catalog_docs() -> tuple[list[str], list[str]]:
    """Beauty item documents in exactly the order of `item_ids.npy`."""
    import sys
    sys.path.insert(0, str(F.ROOT / "src"))
    from amazon_qwen_embedding import product_document
    ids = np.load(F.ROOT / "data/processed/amazon_qwen3_embedding_4b/item_ids.npy").astype(str)
    docs = pd.read_parquet(F.ROOT / "data/processed/amazon_v2/amazon_v2_item_docs.parquet")
    docs["item_id"] = docs["item_id"].astype(str)
    docs = docs.drop_duplicates("item_id").set_index("item_id").loc[ids.tolist()].reset_index()
    return ids.tolist(), [product_document(r) for r in docs.itertuples(index=False)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="amazon", choices=["amazon"])
    ap.add_argument("--encoders", default=",".join(ENCODERS))
    ap.add_argument("--fusion", default="rrf60")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    task = args.task
    OUT.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModel, AutoTokenizer

    arms = {a: F.Arm(task, a) for a in ARMS if (F.RAW / f"{task}__{a}.jsonl").exists()}
    rows = arms["intentq"].rows
    gold = [g for _, g in rows]
    ids, docs = catalog_docs()
    id_index = {v: k for k, v in enumerate(ids)}
    print(f"{len(ids):,} catalogue documents, {len(rows)} rows, arms {list(arms)}")

    csv, per_row = [], {}
    for enc_name in [x.strip() for x in args.encoders.split(",") if x.strip()]:
        hf, pooling, qpre, dpre = ENCODERS[enc_name]
        print(f"== {enc_name} ({hf})", flush=True)
        tok = AutoTokenizer.from_pretrained(hf)
        model = AutoModel.from_pretrained(hf, torch_dtype=torch.float16).cuda().eval()
        cat = torch.as_tensor(encode(model, tok, docs, pooling, dpre)).cuda()  # float32

        for arm_name, arm in arms.items():
            texts = [r["query_text"] or "" for r in arm.recs]
            uniq = sorted({t for t in texts if t})
            V = encode(model, tok, uniq, pooling, qpre)
            vec = dict(zip(uniq, V))
            Q = np.zeros((len(texts), V.shape[1]), dtype=np.float32)
            for i, t in enumerate(texts):
                if t:
                    Q[i] = vec[t]
            # rank the catalogue for every (row, lane)
            top = np.zeros((len(texts), 1000), dtype=np.int32)
            for s in range(0, len(texts), 256):
                q = torch.as_tensor(Q[s:s + 256]).cuda()
                sc = q @ cat.T
                top[s:s + 256] = torch.topk(sc, 1000, dim=1)[1].cpu().numpy().astype(np.int32)
                del sc, q

            vals = np.zeros(len(rows))
            r100 = np.zeros(len(rows))
            for i, key in enumerate(rows):
                lanes = arm.by_row.get(key, {})
                if not lanes:
                    continue
                lists = [(top[n], np.arange(1000, 0, -1).astype(np.float32))
                         for _, n in sorted(lanes.items()) if arm.recs[n]["parsed"]]
                if not lists:
                    continue
                fused = (F.fuse(lists, args.fusion, 1000) if len(lists) > 1 else lists[0][0])
                tids = F.observed_targets(arm, key[0])
                keys = [id_index[t] for t in tids if t in id_index]
                if not keys:
                    continue
                r = F.ranks_in(np.asarray(fused), keys, len(ids) + 1)
                m = C.metrics_from_ranks(r, len(keys))
                vals[i], r100[i] = m["ndcg10"], m["recall100"]
            macro, nat = F.macro_and_natfreq(task, vals, gold)
            mac100, _ = F.macro_and_natfreq(task, r100, gold)
            per_row[f"{enc_name}|{arm_name}"] = vals
            csv.append(dict(encoder=enc_name, arm=arm_name, ndcg10_macro=macro,
                            ndcg10_natfreq=nat, recall100_macro=mac100))
            print(f"   {arm_name:16s} NDCG@10 macro {macro:.4f}  R@100 {mac100:.4f}", flush=True)
        del cat, model
        torch.cuda.empty_cache()

    # the Qwen numbers on identical rows, for the "does it transfer" comparison
    qwen = {}
    for arm_name, arm in arms.items():
        vals = np.zeros(len(rows))
        for i, key in enumerate(rows):
            lanes = arm.by_row.get(key, {})
            if not lanes:
                continue
            lists = [arm.ranked(n, 1000) for _, n in sorted(lanes.items())]
            lists = [x for x in lists if len(x[0])]
            if not lists:
                continue
            fused = F.fuse(lists, args.fusion, 1000) if len(lists) > 1 else lists[0][0]
            tids = F.observed_targets(arm, key[0])
            keys = arm.target_keys(0, list(tids))
            if not keys:
                continue
            vals[i] = C.metrics_from_ranks(
                F.ranks_in(np.asarray(fused), keys, len(ids) + 1), len(keys))["ndcg10"]
        qwen[arm_name] = vals
        macro, nat = F.macro_and_natfreq(task, vals, gold)
        csv.append(dict(encoder="Qwen3-Embedding-4B (trained against)", arm=arm_name,
                        ndcg10_macro=macro, ndcg10_natfreq=nat, recall100_macro=float("nan")))
        per_row[f"qwen|{arm_name}"] = vals

    df = pd.DataFrame(csv)
    df.to_csv(OUT / "table.csv", index=False)
    L = ["# G2 — cross-retriever robustness (Beauty)", "",
         f"No retraining anywhere: INTENT-Q's already-generated queries are re-encoded and the "
         f"catalogue re-indexed with each encoder. Fusion `{args.fusion}`, no intent label read. "
         f"{len(rows)} rows.", "",
         "| encoder | arm | NDCG@10 (MACRO) | Nat.-freq wtd | Δ INTENT-Q − single-query [95% CI] | p |",
         "|---|---|---|---|---|---|"]
    for enc in df["encoder"].unique():
        sub = df[df["encoder"] == enc]
        for _, r in sub.iterrows():
            key = f"{'qwen' if enc.startswith('Qwen') else enc}|{r['arm']}"
            d = "—"
            p = "—"
            if r["arm"] == "intentq":
                sq = f"{'qwen' if enc.startswith('Qwen') else enc}|single_trained"
                if sq in per_row:
                    b = F.paired_bootstrap(per_row[key], per_row[sq], args.boot)
                    d = f"{b['diff']:+.4f} [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}]"
                    p = f"{b['p']:.3f}"
            L.append(f"| {enc} | {r['arm']} | {r['ndcg10_macro']:.4f} | {r['ndcg10_natfreq']:.4f} "
                     f"| {d} | {p} |")
    (OUT / "table.md").write_text("\n".join(L) + "\n")
    np.savez_compressed(OUT / "per_row.npz", **per_row, gold=np.asarray(gold))
    print("\n".join(L))
    print(f"\nwrote {OUT}/table.md and table.csv")


if __name__ == "__main__":
    main()
