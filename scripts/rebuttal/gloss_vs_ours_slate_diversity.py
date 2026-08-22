"""Why their five-item slate and our fused top-5 are not the same object: look at the items.

Their queries and ours are both scored in the same pipeline elsewhere; this script asks what the two
candidate slates actually contain. The concern it tests is concrete: their five beam queries are five
different synthetic titles, so each retrieves in a different neighbourhood, while our fused list's
head can be dominated by one lane, in which case our "top-5" is five near-duplicates of one another.

For every sampled user it builds four slates from the same 12,094-item 2014 catalogue:

  gloss_slate   their rule on their 5 beam queries - each query's top-1, deduplicated
  gloss_fused   our rule on their 5 queries        - fuse the top-1000 lists, take 5
  ours_slate    their rule on our 4 intent lanes   - each lane's top-1, deduplicated
  ours_fused    our rule on our 4 lanes            - fuse, take 5   (what we have been reporting)

and reports diversity as distinct `cat_fine` and distinct brands inside the slate, plus recall so the
diversity numbers can be read against whether the target was actually found.

Generation runs at a deliberately small `--gpu-mem` because a training job normally owns the cards;
vLLM reads that as a fraction of *total* memory, so 0.12 is ~10GB of the ~27GB left free.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-file", default="data/gloss/beauty_llama8b_test.json")
    ap.add_argument("--prefix", default="b14")
    ap.add_argument("--checkpoint",
                    default="/home/ubuntu/Project/checkpoints/amazon_multi_intent_400step/global_step_400/actor/merged_hf")
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-rows", type=int, default=256)
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--gpu-mem", type=float, default=0.12)
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()

    gloss = {str(g["reviewer_id"]): g for g in json.load(open(ROOT / a.gen_file))}

    # Our rows for the same users, from the multi-intent test set: one row per (user, target).
    import glob
    md = pd.concat([pd.read_parquet(f) for f in
                    sorted(glob.glob(str(ROOT / f"data/processed/{a.prefix}_multi_intent/test-*.parquet")))],
                   ignore_index=True)
    md["user_id"] = md["extra_info"].apply(lambda x: str(x["user_id"]))
    md["target"] = md["reward_model"].apply(lambda x: str(json.loads(x["ground_truth"])["target_item"]))
    md = md.drop_duplicates("user_id")
    md = md[md["user_id"].isin(gloss.keys())].reset_index(drop=True)
    rng = np.random.RandomState(0)
    md = md.iloc[np.sort(rng.permutation(len(md))[:a.n_rows])].reset_index(drop=True)
    print(f"{len(md):,} users shared with their file", flush=True)

    meta = pd.read_parquet(ROOT / f"data/processed/{a.prefix}_item_meta.parquet").set_index("item_id")
    title, cat, brand = meta["title"].to_dict(), meta["cat_fine"].to_dict(), meta["brand"].to_dict()

    from category_fusion_eval import context_of                      # same context extraction
    from amazon_multi_intent_prompt import build_messages
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    msgs, owner = [], []
    for i in range(len(md)):
        c = context_of(list(md["prompt"].iloc[i])[-1]["content"])
        for it in INTENTS:
            msgs.append(build_messages(intent=it, **c))
            owner.append((i, it))
    tok = AutoTokenizer.from_pretrained(a.checkpoint)
    llm = LLM(model=a.checkpoint, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=4096, enforce_eager=True, seed=0)
    gen = llm.generate([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                        for m in msgs], SamplingParams(temperature=0.0, max_tokens=a.max_tokens))
    del llm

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

    our_q: dict[int, dict[str, str]] = {}
    for (i, it), g in zip(owner, gen):
        our_q.setdefault(i, {})[it] = parse(g.outputs[0].text)

    idx = ROOT / f"data/processed/{a.prefix}_qwen3_embedding_4b"
    ids = np.load(idx / "item_ids.npy", allow_pickle=False).tolist()
    pos = {str(x): j for j, x in enumerate(ids)}
    D = np.asarray(np.load(idx / "item_embeddings.npy", mmap_mode="r"), dtype=np.float32)
    from amazon_qwen_embedding import EmbeddingClient, query_input
    import fusion as F
    cli = EmbeddingClient()

    def rank_lists(queries: list[str]):
        live = [q for q in queries if q]
        if not live:
            return []
        qe = np.asarray(cli.embed([query_input(q) for q in live]), dtype=np.float32)
        S = qe @ D.T
        out = []
        for j in range(S.shape[0]):
            part = np.argpartition(-S[j], 1000)[:1000]
            o = part[np.argsort(-S[j, part])]
            out.append((o, S[j, o]))
        return out

    def slate_of(lists):            # their rule: per-query top-1, dedup, ordered by own score
        d: dict[int, float] = {}
        for o, s in lists:
            d[int(o[0])] = max(d.get(int(o[0]), -1e9), float(s[0]))
        return [k for k, _ in sorted(d.items(), key=lambda kv: -kv[1])]

    def fused_of(lists, k=5):
        if not lists:
            return []
        f = F.fuse([(o, s) for o, s in lists], "zmax", 1000)
        f = f[0] if isinstance(f, tuple) else f
        return [int(x) for x in np.asarray(f)[:k]]

    def div(sl):
        its = [str(ids[j]) for j in sl]
        return (len(sl), len({cat.get(i) for i in its}), len({brand.get(i) for i in its if brand.get(i)}))

    recs, shown = [], 0
    for i in range(len(md)):
        u = md["user_id"].iloc[i]
        tgt = md["target"].iloc[i]
        if tgt not in pos:
            continue
        ti = pos[tgt]
        gl = rank_lists([re.sub(r"^Title:\s*", "", q).strip() for q in gloss[u]["generated_sequences"]])
        ou = rank_lists([our_q.get(i, {}).get(it, "") for it in INTENTS])
        # Sequential recommendation almost never repeats a purchase: the held-out target is in the
        # user's own history for 0.03% of these users. So anything already bought is a wasted slot,
        # and most baselines on this benchmark drop seen items. Measure how many slots we waste and
        # what removing them is worth, before proposing it as a change.
        seen = {pos[x] for x in gloss[u]["seen_asins"] if x in pos}
        sl = {"gloss_slate": slate_of(gl), "gloss_fused": fused_of(gl),
              "ours_slate": slate_of(ou), "ours_fused": fused_of(ou),
              "ours_fused_unseen": [x for x in fused_of(ou, 50) if x not in seen][:5],
              "gloss_fused_unseen": [x for x in fused_of(gl, 50) if x not in seen][:5]}
        r = {"user": u,
             "ours_fused_seen_slots": sum(1 for x in sl["ours_fused"] if x in seen),
             "gloss_fused_seen_slots": sum(1 for x in sl["gloss_fused"] if x in seen)}
        for nm, s in sl.items():
            n, nc, nb = div(s)
            r[f"{nm}_n"], r[f"{nm}_cats"], r[f"{nm}_brands"] = n, nc, nb
            r[f"{nm}_hit"] = int(ti in s)
        recs.append(r)
        if shown < a.examples:
            shown += 1
            print("\n" + "=" * 100)
            print(f"user {u}\nTARGET  {tgt}  [{cat.get(tgt)}] [{brand.get(tgt)}]  {str(title.get(tgt))[:110]}")
            print("history:")
            for h in gloss[u]["seen_asins"][-5:]:
                print(f"   [{cat.get(h)}] {str(title.get(h))[:95]}")
            print("\n-- THEIR 5 beam queries -> each query's top-1")
            for q, (o, s) in zip(gloss[u]["generated_sequences"], gl):
                it = str(ids[int(o[0])])
                print(f"   Q: {re.sub(r'^Title:s*','',q)[:88]}")
                print(f"      -> [{cat.get(it)}] {str(title.get(it))[:88]}{'   <== TARGET' if it==tgt else ''}")
            print("\n-- OUR 4 lane queries -> each lane's top-1")
            for it_name, (o, s) in zip(INTENTS, ou):
                iid = str(ids[int(o[0])])
                print(f"   {it_name}: {our_q.get(i,{}).get(it_name,'')[:80]}")
                print(f"      -> [{cat.get(iid)}] {str(title.get(iid))[:88]}{'   <== TARGET' if iid==tgt else ''}")
            print("\n-- OUR fused top-5 (zmax)")
            for j in sl["ours_fused"]:
                iid = str(ids[j])
                print(f"   [{cat.get(iid)}] {str(title.get(iid))[:88]}{'   <== TARGET' if iid==tgt else ''}")

    R = pd.DataFrame(recs)
    print("\n" + "=" * 100)
    print(f"aggregate over {len(R):,} users")
    for nm in ("gloss_slate", "gloss_fused", "gloss_fused_unseen", "ours_slate", "ours_fused", "ours_fused_unseen"):
        print(f"  {nm:12s} slate size {R[f'{nm}_n'].mean():.2f} | distinct cat_fine "
              f"{R[f'{nm}_cats'].mean():.2f} | distinct brands {R[f'{nm}_brands'].mean():.2f} | "
              f"hit@slate {R[f'{nm}_hit'].mean():.4f}")
    p = ROOT / f"results/rebuttal/slate_diversity__{a.label}.parquet"
    R.to_parquet(p, index=False)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
