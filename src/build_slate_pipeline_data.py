"""Data for the slate pipeline: one row per shopper, one response naming all m products.

Derived from `{prefix}_multi_intent` so the shoppers, the split and the targets are the ones every other
run uses. Three outputs:

  {prefix}_slate_sft_{train,val}.parquet   messages; the assistant turn carries the four intent keys.
                                           All four are filled with the held-out item's own title: this
                                           stage teaches the output shape only, because there is one
                                           true next purchase and no per-intent labels for it. Diversity
                                           is not supervised, it is what the slate reward pays for, and
                                           starting from a collapsed slate is fine because duplicate
                                           guesses lower the fused rank directly.
  {prefix}_slate_grpo/{train,valid,test}   one row per shopper, ground_truth carries `seen_titles` so the
                                           reward can report how often a guess names a past purchase.
  {prefix}_slate_grpo_balanced_400/        3,150 shoppers, matching the 12,600-row budget of the other
                                           runs at four guesses per row.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--sft-source", default=None)
    ap.add_argument("--users", type=int, default=3150)
    ap.add_argument("--val-users", type=int, default=32)
    ap.add_argument("--max-title-chars", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from category_fusion_eval import context_of
    import slate_lane_prompt as SLATE
    INTENTS = SLATE.INTENTS

    out = ROOT / "data/processed"
    meta = pd.read_parquet(out / f"{a.prefix}_item_meta.parquet").set_index("item_id")
    title = meta["title"].astype(str).to_dict()
    inter = pd.read_parquet(out / f"{a.prefix}_interactions.parquet")
    hist = inter.groupby("user_id")["item_id"].apply(lambda s: [str(x) for x in s]).to_dict()
    rng = np.random.RandomState(a.seed)

    def rows_for(src: str, split: str):
        fs = sorted(glob.glob(str(out / f"{src}/{split}-*.parquet")))
        if not fs:
            return pd.DataFrame()
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        d["_u"] = d["extra_info"].apply(lambda x: str(x["user_id"]))
        return d.drop_duplicates("_u").reset_index(drop=True)   # one row per shopper

    grpo_dir = out / f"{a.prefix}_slate_grpo"
    grpo_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        d = rows_for(f"{a.prefix}_multi_intent", split)
        if not len(d):
            continue
        recs = []
        for i in range(len(d)):
            gt = json.loads(d["reward_model"].iloc[i]["ground_truth"])
            u, tgt = str(gt.get("user_id")), str(gt.get("target_item"))
            ctx = context_of(list(d["prompt"].iloc[i])[-1]["content"])
            gt = {k: v for k, v in gt.items() if k != "intent"}
            gt["seen_titles"] = [title.get(x, "") for x in hist.get(u, []) if x != tgt]
            rm = dict(d["reward_model"].iloc[i]); rm["ground_truth"] = json.dumps(gt)
            ei = dict(d["extra_info"].iloc[i]); ei.pop("intent", None)
            recs.append({"data_source": d["data_source"].iloc[i],
                         "prompt": SLATE.build_messages(**ctx),
                         "ability": d["ability"].iloc[i], "reward_model": rm, "extra_info": ei})
        df = pd.DataFrame(recs)
        for si, s0 in enumerate(range(0, len(df), 20000)):
            df.iloc[s0:s0 + 20000].to_parquet(grpo_dir / f"{split}-{si:05d}.parquet", index=False)
        print(f"{split}: {len(df):,} shoppers -> {grpo_dir}", flush=True)

    # SFT: shape only, all four fields = the held-out title.
    sft = []
    for split in ("train", "valid"):
        d = rows_for(a.sft_source or f"{a.prefix}_multi_intent", split)
        for i in range(len(d)):
            gt = json.loads(d["reward_model"].iloc[i]["ground_truth"])
            t = " ".join(str(title.get(str(gt.get("target_item")), "")).split())[:a.max_title_chars]
            if not t:
                continue
            ctx = context_of(list(d["prompt"].iloc[i])[-1]["content"])
            ans = json.dumps({k: t for k in INTENTS}, ensure_ascii=False)
            sft.append({"messages": SLATE.build_messages(**ctx)
                        + [{"role": "assistant", "content": f"<answer>{ans}</answer>"}],
                        "split": split})
    S = pd.DataFrame(sft)
    tr, va = S[S["split"] == "train"], S[S["split"] == "valid"]
    va = va.iloc[np.sort(rng.permutation(len(va))[:max(64, min(len(va), 512))])] if len(va) else tr.head(64)
    tr[["messages"]].reset_index(drop=True).to_parquet(out / f"{a.prefix}_slate_sft_train.parquet", index=False)
    va[["messages"]].reset_index(drop=True).to_parquet(out / f"{a.prefix}_slate_sft_val.parquet", index=False)
    print(f"SFT: train {len(tr):,} | val {len(va):,}", flush=True)

    bal = out / f"{a.prefix}_slate_grpo_balanced_400"
    bal.mkdir(parents=True, exist_ok=True)
    for split, n, name in (("train", a.users, "train"), ("valid", a.val_users, "val")):
        fs = sorted(glob.glob(str(grpo_dir / f"{split}-*.parquet")))
        if not fs:
            continue
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        d = d.iloc[np.sort(rng.permutation(len(d))[:min(n, len(d))])].reset_index(drop=True)
        d.to_parquet(bal / f"{name}-00000.parquet", index=False)
        print(f"balanced {name}: {len(d):,} shoppers -> {bal}")


if __name__ == "__main__":
    main()
