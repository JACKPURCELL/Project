"""All data for the point-at pipeline, derived from the existing intent rows so nothing else moves.

Reads `{prefix}_multi_intent/{train,valid,test}` and writes three things:

  {prefix}_title_sft_{train,val}.parquet          messages for verl's SFT trainer, assistant turn is
                                                  the held-out item's catalogue title
  {prefix}_title_multi_intent/{train,valid,test}   the GRPO dataset: identical rows, identical
                                                  ground_truth and extra_info, prompt replaced by the
                                                  naming prompt
  {prefix}_title_multi_intent_balanced_400/        the 3,200-per-intent training slice, same
                                                  construction as every other run

The context blocks are pulled back out of the stored descriptive prompt and re-rendered, and the
round-trip is asserted against the original for a sample of rows, so purchase history, recent
purchases and trending context are byte-identical between the two pipelines. That is what makes a
comparison between the descriptive and the naming policy a comparison of the requested output only.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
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
    ap.add_argument("--sft-source", default=None,
                    help="rows the naming SFT learns from, default {prefix}_multi_intent. Passing "
                         "{prefix}_all_multi_intent widens it from rule-firing purchases (10,171 "
                         "users here) to every held-out purchase (15,183), which matters because the "
                         "capability being copied is title memorisation and GLoSS supervises it on all "
                         "22,363 users. The GRPO dataset is always built from {prefix}_multi_intent so "
                         "the RL stage stays on the published row set.")
    ap.add_argument("--max-title-chars", type=int, default=300)
    ap.add_argument("--per-intent", type=int, default=3200)
    ap.add_argument("--all-lanes", action="store_true",
                    help="build the training slice by shopper with all four intent prompts per "
                         "shopper, instead of by intent. The intent rules fire on 1.53 of 4 lanes for "
                         "an average purchase, so sampling per intent leaves most shoppers with a "
                         "single lane (5,677 of 8,856 at 3,200 per intent) and a slate reward has no "
                         "slate to score. Inference always runs all four lanes regardless of labels, "
                         "so this also removes a train/serve mismatch. The target is the shopper's "
                         "actual next purchase, shared by their four lanes, which is already how the "
                         "rules label it when several fire.")
    ap.add_argument("--val-per-intent", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from category_fusion_eval import context_of
    import amazon_multi_intent_prompt as DESC
    import title_lane_prompt as TITLE

    meta = pd.read_parquet(ROOT / f"data/processed/{a.prefix}_item_meta.parquet").set_index("item_id")
    title = meta["title"].astype(str).to_dict()
    out = ROOT / "data/processed"
    # The reward masks the shopper's own purchases before ranking, so the item list has to travel with
    # the row. Copying a history title was the naming policy's degenerate optimum and the unmasked
    # reward paid for it; the target repeats a past purchase for 0.03% of rows, so masking costs
    # nothing real. Taken from the interactions table rather than parsed out of the prompt, because the
    # prompt caps the history at 30 items while the mask should cover everything the shopper bought.
    _in = pd.read_parquet(ROOT / f"data/processed/{a.prefix}_interactions.parquet")
    _hist = _in.groupby("user_id")["item_id"].apply(lambda s: [str(x) for x in s]).to_dict()
    grpo_dir = out / f"{a.prefix}_title_multi_intent"
    grpo_dir.mkdir(parents=True, exist_ok=True)

    checked = 0
    sft_rows, counts = [], {}
    for split in ("train", "valid", "test"):
        fs = sorted(glob.glob(str(out / f"{a.prefix}_multi_intent/{split}-*.parquet")))
        if not fs:
            continue
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        new_prompts, keep = [], []
        for i in range(len(d)):
            gt = json.loads(d["reward_model"].iloc[i]["ground_truth"])
            intent = gt.get("intent")
            user_msg = list(d["prompt"].iloc[i])[-1]["content"]
            ctx = context_of(user_msg)
            if checked < 200:      # the context must survive the round trip, or the two pipelines diverge
                rebuilt = DESC.build_messages(intent=intent, **ctx)[-1]["content"]
                assert rebuilt == user_msg, f"context round-trip mismatch at {split}:{i}"
                checked += 1
            new_prompts.append(TITLE.build_messages(intent=intent, **ctx))
            keep.append(i)
        d = d.iloc[keep].reset_index(drop=True)
        d["prompt"] = new_prompts
        rm = []
        for i in range(len(d)):
            g = json.loads(d["reward_model"].iloc[i]["ground_truth"])
            tgt = str(g.get("target_item"))
            g["seen_items"] = [x for x in _hist.get(str(g.get("user_id")), []) if x != tgt]
            row = dict(d["reward_model"].iloc[i])
            row["ground_truth"] = json.dumps(g)
            rm.append(row)
        d["reward_model"] = rm
        for si, start in enumerate(range(0, len(d), 20000)):
            d.iloc[start:start + 20000].to_parquet(grpo_dir / f"{split}-{si:05d}.parquet", index=False)
        counts[split] = len(d)
    print(f"GRPO rows: {counts} -> {grpo_dir}", flush=True)
    print(f"context round-trip verified on {checked} rows", flush=True)

    src = a.sft_source or f"{a.prefix}_multi_intent"
    for split in ("train", "valid"):
        for f in sorted(glob.glob(str(out / f"{src}/{split}-*.parquet"))):
            d = pd.read_parquet(f)
            for i in range(len(d)):
                gt = json.loads(d["reward_model"].iloc[i]["ground_truth"])
                ctx = context_of(list(d["prompt"].iloc[i])[-1]["content"])
                t = " ".join(str(title.get(str(gt.get("target_item")), "")).split())[:a.max_title_chars]
                if not t:
                    continue
                sft_rows.append({"messages": TITLE.build_messages(intent=gt["intent"], **ctx) + [
                    {"role": "assistant",
                     "content": "<answer>" + json.dumps({"query": t}, ensure_ascii=False) + "</answer>"}],
                    "split": split, "intent": gt["intent"]})
    print(f"SFT source: {src}", flush=True)

    S = pd.DataFrame(sft_rows)
    tr, va = S[S["split"] == "train"], S[S["split"] == "valid"]
    rng = np.random.RandomState(a.seed)
    va = va.iloc[np.sort(rng.permutation(len(va))[:max(64, min(len(va), 512))])]
    tr[["messages"]].reset_index(drop=True).to_parquet(out / f"{a.prefix}_title_sft_train.parquet", index=False)
    va[["messages"]].reset_index(drop=True).to_parquet(out / f"{a.prefix}_title_sft_val.parquet", index=False)
    print(f"SFT: train {len(tr):,} | val {len(va):,}", flush=True)

    bal = out / f"{a.prefix}_title_multi_intent_balanced_400"
    bal.mkdir(parents=True, exist_ok=True)
    if a.all_lanes:
        INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]
        for split, n_users, name in (("train", a.per_intent, "train"),
                                     ("valid", a.val_per_intent, "val")):
            fs = sorted(glob.glob(str(grpo_dir / f"{split}-*.parquet")))
            if not fs:
                continue
            d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
            d["_u"] = d["extra_info"].apply(lambda x: str(x["user_id"]))
            d = d.drop_duplicates("_u")                       # one row per shopper as the template
            users = pd.Series(d["_u"].unique())
            users = users.iloc[np.sort(rng.permutation(len(users))[:min(n_users, len(users))])]
            d = d[d["_u"].isin(set(users))].reset_index(drop=True)
            rows = []
            for i in range(len(d)):
                base_gt = json.loads(d["reward_model"].iloc[i]["ground_truth"])
                ctx = context_of(list(d["prompt"].iloc[i])[-1]["content"])
                for it in INTENTS:                            # all four lanes, one shared target
                    g = dict(base_gt); g["intent"] = it
                    ei = dict(d["extra_info"].iloc[i]); ei["intent"] = it
                    rm = dict(d["reward_model"].iloc[i]); rm["ground_truth"] = json.dumps(g)
                    rows.append({"data_source": d["data_source"].iloc[i],
                                 "prompt": TITLE.build_messages(intent=it, **ctx),
                                 "ability": d["ability"].iloc[i],
                                 "reward_model": rm, "extra_info": ei})
            o = pd.DataFrame(rows)
            o.to_parquet(bal / f"{name}-00000.parquet", index=False)
            print(f"balanced {name}: {len(o):,} rows over {len(d):,} shoppers, 4 lanes each -> {bal}")
        ex = json.loads(pd.read_parquet(out / f"{a.prefix}_title_sft_train.parquet")["messages"]
                        .iloc[0][-1]["content"].replace("<answer>", "").replace("</answer>", ""))
        print("SFT target 示例:", ex["query"][:120])
        return
    for split, per, name in (("train", a.per_intent, "train"), ("valid", a.val_per_intent, "val")):
        fs = sorted(glob.glob(str(grpo_dir / f"{split}-*.parquet")))
        if not fs:
            continue
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        d["intent"] = d["extra_info"].apply(lambda x: x["intent"])
        parts = []
        for it, g in d.groupby("intent", sort=True):
            take = min(per, len(g))
            if take < per:
                print(f"  !! {split}/{it} only {len(g)} rows, wanted {per}")
            parts.append(g.iloc[np.sort(rng.permutation(len(g))[:take])])
        o = pd.concat(parts, ignore_index=True).drop(columns=["intent"])
        # Sorted by shopper, not shuffled: the group reward pays each lane its marginal contribution to
        # the fused slate, which requires one shopper's lanes to be adjacent prompts. verl keeps dataset
        # order (data.shuffle=False) and repeats each prompt rollout_n times consecutively, so adjacency
        # here is what makes the slate available inside a batch. The user order itself is shuffled, so
        # batches stay i.i.d. across shoppers.
        o["_u"] = o["extra_info"].apply(lambda x: str(x["user_id"]))
        order = {u: r for r, u in enumerate(
            pd.Series(o["_u"].unique()).sample(frac=1.0, random_state=a.seed))}
        o = (o.assign(_r=o["_u"].map(order)).sort_values(["_r", "_u"], kind="mergesort")
             .drop(columns=["_u", "_r"]).reset_index(drop=True))
        o.to_parquet(bal / f"{name}-00000.parquet", index=False)
        print(f"balanced {name}: {len(o):,} rows -> {bal}")
    ex = json.loads(pd.read_parquet(out / f"{a.prefix}_title_sft_train.parquet")["messages"].iloc[0][-1]["content"]
                    .replace("<answer>", "").replace("</answer>", ""))
    print("SFT target 示例:", ex["query"][:120])


if __name__ == "__main__":
    main()
