"""Zero-shot Amazon-C4: does intent decomposition help before any training?

Two stages so the expensive halves can run independently and be resumed:

    --stage gen   write one query per (row, lane) to jsonl.  `--model 4b` runs
                  Qwen3-4B-Instruct-2507 in-process on vLLM; `--model sonnet` runs
                  us.anthropic.claude-sonnet-4-6 through Bedrock.
    --stage eval  embed those queries, rank the 1.06M catalogue, and write per-lane metrics,
                  the fused arm, and the target's global-rank distribution.

Sampling is fixed by seed so every arm and both models score **the same rows**, which is what
makes the paired bootstrap in `fusion.py` legal. Sonnet runs on a prefix of the 4B row list
(`--n-rows` smaller), so its rows stay a strict subset and 4B-vs-Sonnet is still paired.

The four questions this is built to answer, before committing a training run:
  1. how far apart the lanes actually land (a prior on collapse risk),
  2. whether `object` is bimodal — the high-risk/high-reward lane,
  3. whether `persona`'s contribution concentrates on the 26.8% of queries carrying user cues,
  4. where the target sits in a 1M catalogue at all, which decides whether the headline metric
     should be @10 or @100 and whether a linear AUC term is usable at this scale.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

import c4_prompt as P  # noqa: E402
from amazon_qwen_embedding import EmbeddingClient, query_input  # noqa: E402

SCRATCH = Path("/tmp/claude-1000/-home-ubuntu-Project/"
               "bbf96907-d417-4883-9d1f-20e1aa1833bd/scratchpad")
TEST_CSV = SCRATCH / "c4_test.csv"
INDEX = ROOT / "data/processed/c4_qwen3_embedding_4b"
OUT = ROOT / "results/rebuttal/raw"
LANES = ["object", "function", "constraint", "persona"]
POLICY = "Qwen/Qwen3-4B-Instruct-2507"


def sample_rows(n: int, seed: int = 0, qids: Path | None = None):
    """Sample n rows. With `qids`, sample only from that id list.

    The held-out split matters: the zero-shot sweep drew from all 21,223 queries, but 15,000 of
    them are now training queries, so any base-vs-trained table has to be rebuilt on test qids
    only or it compares a trained policy against its own training data.
    """
    import pandas as pd
    df = pd.read_csv(TEST_CSV)
    if qids is not None:
        keep = {int(x) for x in json.loads(Path(qids).read_text())}
        df = df[df["qid"].isin(keep)].reset_index(drop=True)
    idx = np.random.RandomState(seed).permutation(len(df))[:n]
    return df.iloc[np.sort(idx)].reset_index(drop=True)


def parse_query(text: str) -> tuple[str, bool]:
    """Extract the JSON `query` field. Returns ("", False) when the generation did not parse —
    an unparsed lane must contribute nothing downstream, never a fallback string (see fusion.py)."""
    import re
    m = re.search(r"<answer>(.*?)</answer>", text or "", re.S)
    blob = m.group(1) if m else (text or "")
    m2 = re.search(r"\{.*\}", blob, re.S)
    if not m2:
        return "", False
    try:
        q = json.loads(m2.group(0)).get("query", "")
    except Exception:  # noqa: BLE001 — a malformed object is a parse failure, not an error
        return "", False
    q = " ".join(str(q).split())
    return (q, True) if q else ("", False)


# --------------------------------------------------------------------------- gen

def gen_4b(msgs_list, max_tokens: int, gpu_mem: float, tp: int, model: str = POLICY):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(model)
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
               for m in msgs_list]
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=gpu_mem,
              max_model_len=4096, enforce_eager=True, tensor_parallel_size=tp, seed=0)
    gen = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens))
    return [(g.outputs[0].text, g.outputs[0].finish_reason == "length") for g in gen]


def gen_sonnet(msgs_list, max_tokens: int, workers: int):
    import boto3
    from botocore.config import Config
    sys.path.insert(0, str(ROOT / "src"))
    from build_profiles import call_bedrock
    cli = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"),
                       config=Config(read_timeout=120, retries={"max_attempts": 3}))
    out: list = [None] * len(msgs_list)
    done = [0]
    t0 = time.time()

    def one(i):
        m = msgs_list[i]
        try:
            txt, _ = call_bedrock(cli, m[0]["content"], m[1]["content"], max_tokens=max_tokens)
            out[i] = (txt, False)
        except Exception as e:  # noqa: BLE001 — a dead call is a parse failure for that lane only
            out[i] = (f"__ERROR__ {type(e).__name__}: {e}", False)
        done[0] += 1
        if done[0] % 200 == 0:
            r = done[0] / (time.time() - t0)
            print(f"  {done[0]:,}/{len(msgs_list):,} | {r:.1f}/s | "
                  f"eta {(len(msgs_list)-done[0])/max(r,1e-9)/60:.0f} min", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, range(len(msgs_list))))
    return out


def stage_gen(a) -> None:
    df = sample_rows(a.n_rows, a.seed, a.qids)
    if a.arm == "raw":
        # The floor: hand the shopper's narrative to the retriever untouched. No model runs, so
        # this arm is identical for both models and is generated once.
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w") as f:
            for i in range(len(df)):
                q = " ".join(str(df.iloc[i]["query"]).split())
                f.write(json.dumps({
                    "row": i, "lane": "raw", "qid": int(df.iloc[i]["qid"]),
                    "target": str(df.iloc[i]["item_id"]), "query": q, "parsed": True,
                    "truncated": False, "raw_words": len(q.split()),
                    "query_words": len(q.split())}) + "\n")
        print(f"wrote {a.out}  {len(df):,} raw queries")
        return
    default_lanes = (P.V1_LANES if a.arm == "v1" else
                     P.V4_LANES if a.arm == "v4" else LANES)
    if a.arm in ("perintent", "v1", "v4"):
        lanes = a.lanes.split(",") if a.lanes else default_lanes
    elif a.arm == "rev_single":
        lanes = ["rev_single"]
    else:
        lanes = ["single"]
    jobs, msgs = [], []
    for i in range(len(df)):
        q = str(df.iloc[i]["query"])
        for lane in lanes:
            jobs.append((i, lane))
            msgs.append(
                P.build_v4_messages(intent=lane, query=q) if a.arm == "v4"
                else P.build_rev_single_messages(query=q) if a.arm == "rev_single"
                else P.build_v1_messages(intent=lane, query=q) if a.arm == "v1"
                        else P.build_messages(intent=lane, query=q) if a.arm == "perintent"
                        else P.build_single_messages(query=q))
    print(f"{len(msgs):,} generations ({len(df):,} rows x {len(lanes)} lane)", flush=True)

    gens = (gen_4b(msgs, a.max_tokens, a.gpu_mem, a.tp, a.checkpoint) if a.model == "4b"
            else gen_sonnet(msgs, a.max_tokens, a.workers))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with a.out.open("w") as f:
        for (i, lane), (txt, trunc) in zip(jobs, gens):
            q, ok = parse_query(txt)
            n_ok += ok
            f.write(json.dumps({
                "row": i, "lane": lane, "qid": int(df.iloc[i]["qid"]),
                "target": str(df.iloc[i]["item_id"]), "query": q, "parsed": bool(ok),
                "truncated": bool(trunc), "raw_words": len((txt or "").split()),
                "query_words": len(q.split())}) + "\n")
    print(f"wrote {a.out}  parse {n_ok}/{len(jobs)} = {n_ok/len(jobs):.3f}")

    if a.merge_into:
        # Splice the regenerated lanes into an existing dump, keeping the original row order so the
        # paired comparisons downstream still line up. Any `rank`/eval fields on the replaced rows
        # are dropped with them, which is correct — those ranks belong to the old queries.
        fresh = {(r["row"], r["lane"]): r for r in
                 (json.loads(x) for x in a.out.open() if x.strip())}
        keep = [json.loads(x) for x in a.merge_into.open() if x.strip()]
        n_sub = 0
        for i, r in enumerate(keep):
            k = (r["row"], r["lane"])
            if k in fresh:
                keep[i] = fresh[k]
                n_sub += 1
        with a.merge_into.open("w") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        print(f"merged {n_sub} rows into {a.merge_into}")


# --------------------------------------------------------------------------- eval

EMB_MAX = 512


def fit(texts: list[str]) -> list[str]:
    """Word-trim only the queries whose wrapped form would blow the embedder's 512-token window."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-4B", local_files_only=True)
    out = []
    for t in texts:
        if len(tok(query_input(t), add_special_tokens=False)["input_ids"]) <= EMB_MAX - 8:
            out.append(t)
            continue
        w = t.split()
        lo, hi = 1, len(w)
        while lo < hi:  # longest word prefix that fits
            mid = (lo + hi + 1) // 2
            n = len(tok(query_input(" ".join(w[:mid])), add_special_tokens=False)["input_ids"])
            lo, hi = (mid, hi) if n <= EMB_MAX - 8 else (lo, mid - 1)
        out.append(" ".join(w[:lo]))
    return out


def stage_eval(a) -> None:
    import torch
    if a.retriever == "blair":
        return stage_eval_blair(a)
    index = a.index or INDEX
    recs = [json.loads(x) for x in a.out.open() if x.strip()]
    n_rows = max(r["row"] for r in recs) + 1
    lanes = sorted({r["lane"] for r in recs})

    ids = np.load(index / "item_ids.npy")
    emb = np.load(index / "item_embeddings.npy")
    pos = {str(x): i for i, x in enumerate(ids)}
    print(f"catalogue {emb.shape}", flush=True)

    live = [r for r in recs if r["parsed"] and r["query"]]
    qs = fit([r["query"] for r in live])
    cli = EmbeddingClient()
    qe = np.concatenate([cli.embed([query_input(t) for t in qs[b:b + 128]])
                         for b in range(0, len(qs), 128)]) if qs else np.zeros((0, emb.shape[1]))
    print(f"embedded {len(qe):,} live queries", flush=True)

    # float32 for the score matrix: a float16 round-off reorders near-ties, and at 1M the head is
    # dense enough that this actually moves ranks.
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = torch.from_numpy(emb).to(dev, torch.float32)
    for r in recs:
        r["rank"] = None
        r["topk"] = None
    step = 64
    for b in range(0, len(live), step):
        Q = torch.from_numpy(qe[b:b + step]).to(dev, torch.float32)
        S = Q @ D.T
        tk = torch.topk(S, a.topk, dim=1)
        for j, r in enumerate(live[b:b + step]):
            ti = pos.get(r["target"])
            r["rank"] = int((S[j] > S[j, ti]).sum().item()) + 1 if ti is not None else None
            r["topk"] = tk.indices[j].cpu().numpy().astype(np.int32)
            r["topk_score"] = tk.values[j].cpu().numpy().astype(np.float16)
        del S, tk
        if (b // step) % 4 == 0:
            print(f"  ranked {min(b+step,len(live)):,}/{len(live):,}", flush=True)

    npz = a.out.with_suffix(".npz")
    np.savez_compressed(
        npz,
        topk=np.stack([r["topk"] if r["topk"] is not None else np.full(a.topk, -1, np.int32)
                       for r in recs]),
        score=np.stack([r["topk_score"] if r["topk"] is not None
                        else np.zeros(a.topk, np.float16) for r in recs]),
        row=np.array([r["row"] for r in recs], np.int32),
        lane=np.array([r["lane"] for r in recs]),
        rank=np.array([r["rank"] if r["rank"] else 0 for r in recs], np.int64),
        parsed=np.array([r["parsed"] for r in recs], bool))
    with a.out.open("w") as f:
        for r in recs:
            f.write(json.dumps({k: v for k, v in r.items()
                                if k not in ("topk", "topk_score")}) + "\n")
    print(f"wrote {npz}")

    # ---- per-lane summary
    def ndcg(rank, k):
        return 1.0 / np.log2(rank + 1) if rank and rank <= k else 0.0

    print(f"\n{'lane':<11} {'parse':>6} {'n@10':>7} {'n@100':>7} {'r@100':>7} "
          f"{'r@1000':>7} {'medrank':>9}")
    for lane in lanes:
        rs = [r for r in recs if r["lane"] == lane]
        rk = [r["rank"] for r in rs if r["rank"]]
        print(f"{lane:<11} {np.mean([r['parsed'] for r in rs]):>6.3f} "
              f"{np.mean([ndcg(r['rank'], 10) for r in rs]):>7.4f} "
              f"{np.mean([ndcg(r['rank'], 100) for r in rs]):>7.4f} "
              f"{np.mean([bool(r['rank'] and r['rank'] <= 100) for r in rs]):>7.4f} "
              f"{np.mean([bool(r['rank'] and r['rank'] <= 1000) for r in rs]):>7.4f} "
              f"{(np.median(rk) if rk else float('nan')):>9.0f}")
    print(f"\n{n_rows:,} rows")


def stage_eval_blair(a) -> None:
    """Same protocol against BLAIR, the retriever Amazon-C4 shipped with and Rec-R1 reports on.

    Two differences from the Qwen path, both from the model card: BLAIR takes queries and documents
    through the identical encoder with no instruction prefix, and it truncates at 512 tokens itself,
    so there is no wrapper to fit the query into and no `query_input`.
    """
    import torch
    from blair_embedding import BlairCatalog, BlairEncoder
    recs = [json.loads(x) for x in a.out.open() if x.strip()]
    lanes = sorted({r["lane"] for r in recs})
    cat = BlairCatalog(str(a.index) if a.index else None)
    pos = {str(x): i for i, x in enumerate(cat.item_ids)}
    emb = np.asarray(cat.embeddings)
    print(f"catalogue {emb.shape}", flush=True)

    live = [r for r in recs if r["parsed"] and r["query"]]
    enc = BlairEncoder()
    qe = enc.encode([r["query"] for r in live], batch=256) if live \
        else np.zeros((0, emb.shape[1]), np.float32)
    print(f"embedded {len(qe):,} live queries", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = torch.from_numpy(emb).to(dev, torch.float32)
    for r in recs:
        r["rank"] = None
        r["topk"] = None
    step = 128
    for b in range(0, len(live), step):
        Q = torch.from_numpy(qe[b:b + step]).to(dev, torch.float32)
        S = Q @ D.T
        tk = torch.topk(S, a.topk, dim=1)
        for j, r in enumerate(live[b:b + step]):
            ti = pos.get(r["target"])
            r["rank"] = int((S[j] > S[j, ti]).sum().item()) + 1 if ti is not None else None
            r["topk"] = tk.indices[j].cpu().numpy().astype(np.int32)
            r["topk_score"] = tk.values[j].cpu().numpy().astype(np.float16)
        del S, tk
        if (b // step) % 4 == 0:
            print(f"  ranked {min(b+step,len(live)):,}/{len(live):,}", flush=True)

    np.savez_compressed(
        a.out.with_suffix(".npz"),
        topk=np.stack([r["topk"] if r["topk"] is not None else np.full(a.topk, -1, np.int32)
                       for r in recs]),
        score=np.stack([r["topk_score"] if r["topk"] is not None
                        else np.zeros(a.topk, np.float16) for r in recs]),
        row=np.array([r["row"] for r in recs], np.int32),
        lane=np.array([r["lane"] for r in recs]),
        rank=np.array([r["rank"] if r["rank"] else 0 for r in recs], np.int64),
        parsed=np.array([r["parsed"] for r in recs], bool))
    with a.out.open("w") as f:
        for r in recs:
            f.write(json.dumps({k: v for k, v in r.items()
                                if k not in ("topk", "topk_score")}) + "\n")

    def ndcg(rank, k):
        return 1.0 / np.log2(rank + 1) if rank and rank <= k else 0.0
    print(f"\n{'lane':<13} {'parse':>6} {'n@10':>7} {'n@100':>7} {'r@100':>7} {'medrank':>9}")
    for lane in lanes:
        rs = [r for r in recs if r["lane"] == lane]
        rk = [r["rank"] for r in rs if r["rank"]]
        print(f"{lane:<13} {np.mean([r['parsed'] for r in rs]):>6.3f} "
              f"{np.mean([ndcg(r['rank'], 10) for r in rs]):>7.4f} "
              f"{np.mean([ndcg(r['rank'], 100) for r in rs]):>7.4f} "
              f"{np.mean([bool(r['rank'] and r['rank'] <= 100) for r in rs]):>7.4f} "
              f"{(np.median(rk) if rk else float('nan')):>9.0f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gen", "eval"], required=True)
    ap.add_argument("--model", choices=["4b", "sonnet"], required=True)
    ap.add_argument("--arm", required=True,
                    choices=["perintent", "single", "raw", "v1", "v4", "rev_single"])
    ap.add_argument("--n-rows", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--lanes", default="", help="regenerate only these lanes (comma-separated)")
    ap.add_argument("--merge-into", type=Path, default=None,
                    help="after gen, replace these lanes' rows inside an existing dump")
    ap.add_argument("--topk", type=int, default=1000)
    ap.add_argument("--index", type=Path, default=None)
    ap.add_argument("--retriever", choices=["qwen", "blair"], default="qwen")
    ap.add_argument("--qids", type=Path, default=None,
                    help="JSON list of qids to sample from (e.g. the held-out split)")
    ap.add_argument("--checkpoint", default=POLICY,
                    help="merged HF dir of a trained policy, or the base model")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = OUT / f"c4__{a.model}_{a.arm}.jsonl"
    (stage_gen if a.stage == "gen" else stage_eval)(a)


if __name__ == "__main__":
    main()
