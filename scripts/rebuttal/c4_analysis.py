"""Read the C4 zero-shot dumps and answer the four questions that gate a training run.

    Q1  divergence  — how far apart do the lanes actually land?  A prior on collapse risk: if the
                      zero-shot lanes already return near-identical lists, GRPO with one shared
                      ground truth will only push them closer.
    Q2  bimodality  — is `object` high-variance (right guess -> rank 1, wrong guess -> nowhere)?
                      That is the lane whose reward shaping matters most.
    Q3  conditioning— is `persona`'s contribution concentrated on the ~27% of queries that carry
                      user/situation cues?  The lane was designed on that claim; this tests it.
    Q4  rank scale  — where does the target actually sit in 1.06M?  This decides @10 vs @100 as
                      the headline metric, and whether a *linear* AUC term has any resolution at
                      this catalogue size (at Beauty's 44k the useful region is ~1.1% of the
                      reward range; at 1M it would be ~0.05%).

Plus the arm table itself: raw query (floor) vs single query vs the fused 4 lanes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
RAW = ROOT / "results/rebuttal/raw"
LANES = ["object", "function", "constraint", "persona"]
V1_LANES = ["v1_literal", "v1_category", "v1_constraint"]

# Same patterns used to size the lanes in the design pass, kept here so Q3 is tested against the
# criterion the lane was built on rather than a fresh post-hoc one.
CUE = {
    "persona": re.compile(
        r"\b(my (son|daughter|wife|husband|kid|child|children|mom|dad|mother|father|dog|cat|"
        r"grandson|granddaughter|baby)|for my|as a |i'?m a |i am a |my hands|my feet|my hair|"
        r"my skin|my back|elderly|senior|toddler|beginner|professional|gift|arthritis|"
        r"sensitive skin|petite|plus.?size|tall|small hands)\b", re.I),
    "constraint": re.compile(
        r"\b(not |n't |without |avoid |too (big|small|large|heavy|tight|loose|long|short)|"
        r"fits?|fit my|compatible|work(s)? with|attach|inch|inches|\bcm\b|\bmm\b|size|"
        r"stainless|plastic|silicone|cotton|leather|metal|wood|glass|rubber|nylon)\b", re.I),
}


def load(name: str):
    p = RAW / f"c4__{name}.jsonl"
    if not p.exists():
        return None
    recs = [json.loads(x) for x in p.open() if x.strip()]
    npz = np.load(p.with_suffix(".npz"), allow_pickle=True) if p.with_suffix(".npz").exists() \
        else None
    return recs, npz


def ndcg(rank, k):
    return 1.0 / np.log2(rank + 1) if rank and rank <= k else 0.0


def per_row(recs, lane, pos_of_qid):
    """rank vector in the reference arm's row order; 0 = target unranked or the lane did not parse.

    Aligned on **qid, never on the dump's own row index**. `sample_rows` sorts the sampled indices
    before numbering them, so a 1,024-row run and a 2,048-row run of the same seed produce nested
    qid sets but almost completely different row numbering (measured: 3 of 1,024 coincide). Joining
    Sonnet's arms against the shared 2,048-row raw floor by row index would silently mis-pair 1,021
    of 1,024 rows and still print a plausible table.
    """
    v = np.zeros(len(pos_of_qid), np.int64)
    for r in recs:
        p = pos_of_qid.get(r["qid"])
        if r["lane"] == lane and r.get("rank") and p is not None:
            v[p] = r["rank"]
    return v


def metrics(ranks):
    return {
        "ndcg@10": float(np.mean([ndcg(r, 10) for r in ranks])),
        "ndcg@100": float(np.mean([ndcg(r, 100) for r in ranks])),
        "recall@10": float(np.mean((ranks > 0) & (ranks <= 10))),
        "recall@100": float(np.mean((ranks > 0) & (ranks <= 100))),
        "recall@1000": float(np.mean((ranks > 0) & (ranks <= 1000))),
        "mrr": float(np.mean(np.where(ranks > 0, 1.0 / np.maximum(ranks, 1), 0.0))),
    }


def fuse_zmax(npz, recs, pos_of_qid, target_idx, lanes, topk=1000):
    """z-normalise each lane's scores, take the per-item max, and re-rank. Unparsed lanes
    contribute nothing (an empty list, never an unordered one — the MIND bug).

    The npz is indexed by the dump's own row numbers, so those are translated through qid into the
    reference arm's row order before anything is compared across arms.
    """
    tk, sc = npz["topk"], npz["score"].astype(np.float32)
    lane_of, row_of = npz["lane"], npz["row"]
    n_rows = len(pos_of_qid)
    # dump-local row -> position in the reference order (absent when this arm skipped that row)
    local_of_pos: dict[int, int] = {}
    for r in recs:
        p = pos_of_qid.get(r["qid"])
        if p is not None:
            local_of_pos[p] = r["row"]
    out = np.zeros(n_rows, np.int64)
    for i in range(n_rows):
        local = local_of_pos.get(i)
        if local is None:
            continue
        pool: dict[int, float] = {}
        for j in np.where(row_of == local)[0]:
            if str(lane_of[j]) not in lanes or tk[j][0] < 0:
                continue
            s = sc[j]
            z = (s - s.mean()) / max(s.std(), 1e-6)
            for it, zz in zip(tk[j], z):
                if zz > pool.get(int(it), -1e9):
                    pool[int(it)] = float(zz)
        if not pool:
            continue
        ti = target_idx[i]
        if ti is None or ti not in pool:
            continue
        rank = 1 + sum(1 for v in pool.values() if v > pool[ti])
        out[i] = rank if rank <= topk else 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="4b")
    ap.add_argument("--out", type=Path, default=ROOT / "results/rebuttal/C4_zeroshot.md")
    ap.add_argument("--index", type=Path,
                    default=ROOT / "data/processed/c4_qwen3_embedding_4b")
    ap.add_argument("--raw-arm", default="raw")
    a = ap.parse_args()

    per = load(f"{a.model}_perintent")
    sin = load(f"{a.model}_single")
    raw = load(a.raw_arm)
    v1 = load(f"{a.model}_v1")
    # A dump exists as soon as generation finishes; its npz only after the eval
    # stage. Treat "generated but not yet ranked" as absent rather than crashing.
    if v1 is not None and v1[1] is None:
        v1 = None
    if per is None:
        sys.exit("no per-intent dump yet")
    precs, pnpz = per
    # The per-intent dump of THIS model defines the row order; every other arm is joined to it by
    # qid, never by its own row numbering (see per_row).
    qid_order, seen = [], set()
    for r in sorted(precs, key=lambda r: r["row"]):
        if r["qid"] not in seen:
            seen.add(r["qid"])
            qid_order.append(r["qid"])
    pos_of_qid = {q: i for i, q in enumerate(qid_order)}
    n_rows = len(qid_order)

    ids = np.load(a.index / "item_ids.npy")
    pos = {str(x): i for i, x in enumerate(ids)}
    tgt = {r["qid"]: r["target"] for r in precs}
    target_idx = [pos.get(tgt.get(q)) for q in qid_order]

    L = []
    W = L.append
    W(f"# Amazon-C4 zero-shot ({a.model}, {n_rows:,} rows, {len(ids):,}-item catalogue)\n")
    W("Frozen retriever Qwen3-Embedding-4B, greedy decode, no training anywhere.\n")

    # ---------------- arms
    #
    # Three candidate lane sets, fused with zmax and nothing tuned:
    #   v1  register rewrites  — literal / category / constraint
    #   v2  inferences         — object / function / persona   (a strict subset of v3's dump: the
    #                            prompts are byte-identical, so v2 needs no separate generation)
    #   v3  merged             — object / function / constraint / persona
    W("\n## Arms\n")
    W("| arm | NDCG@10 | NDCG@100 | R@10 | R@100 | R@1000 | MRR | parse |")
    W("|---|---|---|---|---|---|---|---|")
    rows = {}
    if raw:
        rows["raw query (floor)"] = (per_row(raw[0], "raw", pos_of_qid), 1.0)
    if sin:
        rows["single query"] = (per_row(sin[0], "single", pos_of_qid),
                                float(np.mean([r["parsed"] for r in sin[0]])))
    for lane in LANES:
        rs = [r for r in precs if r["lane"] == lane]
        rows[f"lane: {lane}"] = (per_row(precs, lane, pos_of_qid),
                                 float(np.mean([r["parsed"] for r in rs])))
    if v1:
        for lane in V1_LANES:
            rs = [r for r in v1[0] if r["lane"] == lane]
            if rs:
                rows[f"lane: {lane}"] = (per_row(v1[0], lane, pos_of_qid),
                                         float(np.mean([r["parsed"] for r in rs])))
        rows["**SET v1 = literal+category+constraint**"] = (
            fuse_zmax(v1[1], v1[0], pos_of_qid, target_idx, set(V1_LANES)),
            float(np.mean([r["parsed"] for r in v1[0]])))
    v2_lanes = ["object", "function", "persona"]
    rows["**SET v2 = object+function+persona**"] = (
        fuse_zmax(pnpz, precs, pos_of_qid, target_idx, set(v2_lanes)),
        float(np.mean([r["parsed"] for r in precs if r["lane"] in v2_lanes])))
    fused = fuse_zmax(pnpz, precs, pos_of_qid, target_idx, set(LANES))
    rows["**SET v3 = v2 + constraint (4 lanes)**"] = (
        fused, float(np.mean([r["parsed"] for r in precs])))
    for k, (v, pr) in rows.items():
        m = metrics(v)
        W(f"| {k} | {m['ndcg@10']:.4f} | {m['ndcg@100']:.4f} | {m['recall@10']:.4f} | "
          f"{m['recall@100']:.4f} | {m['recall@1000']:.4f} | {m['mrr']:.4f} | {pr:.3f} |")

    # ---------------- Q4 rank scale
    W(f"\n## Q4 — where the target sits in {len(ids):,} items (decides the metric cutoff)\n")
    W("| arm | p10 | p25 | median | p75 | p90 | share rank>1000 |")
    W("|---|---|---|---|---|---|---|")
    for k, (v, _) in rows.items():
        hit = v[v > 0]
        miss = float(np.mean(v == 0))
        if len(hit) == 0:
            continue
        q = np.percentile(hit, [10, 25, 50, 75, 90])
        W(f"| {k} | {q[0]:.0f} | {q[1]:.0f} | {q[2]:.0f} | {q[3]:.0f} | {q[4]:.0f} | {miss:.3f} |")
    W("\n(Ranks beyond top-1000 are not resolved by this dump, so the percentiles are conditioned "
      "on a hit and the last column carries the rest.)\n")

    # ---------------- Q1 divergence
    W("\n## Q1 — lane divergence (collapse-risk prior)\n")
    W("| set | pair | Jaccard@10 | Jaccard@100 | overlap@1000 |")
    W("|---|---|---|---|---|")
    for set_name, dump, lane_list in (("v3", per, LANES), ("v1", v1, V1_LANES)):
        if dump is None or dump[1] is None:
            continue
        tk, lane_of, row_of = dump[1]["topk"], dump[1]["lane"], dump[1]["row"]
        idx = {(int(row_of[j]), str(lane_of[j])): j for j in range(len(row_of))}
        dump_rows = sorted({r["row"] for r in dump[0]})
        for i_ in range(len(lane_list)):
            for j_ in range(i_ + 1, len(lane_list)):
                A, B = lane_list[i_], lane_list[j_]
                j10, j100, j1k = [], [], []
                for r in dump_rows:
                    ja, jb = idx.get((r, A)), idx.get((r, B))
                    if ja is None or jb is None or tk[ja][0] < 0 or tk[jb][0] < 0:
                        continue
                    for k, acc in ((10, j10), (100, j100), (1000, j1k)):
                        sa, sb = set(tk[ja][:k].tolist()), set(tk[jb][:k].tolist())
                        acc.append(len(sa & sb) / len(sa | sb))
                if not j10:
                    continue
                W(f"| {set_name} | {A} ∩ {B} | {np.mean(j10):.3f} | {np.mean(j100):.3f} | "
                  f"{np.mean(j1k):.3f} |")
    W("\nFor reference, the same statistic on the tasks already in the paper is reported in "
      "`G_gating_diversity`; a Jaccard@10 near 0 means the lanes are genuinely retrieving "
      "different regions of the catalogue and fusion has something to combine. The comparison "
      "that matters here is v1 against v3: v1 splits by **register** (the same content rewritten "
      "into title language, description language, spec language) and v3 splits by **inference** "
      "(different conclusions drawn about the product), and only one of those needs to produce "
      "lists that differ.\n")

    # ---------------- Q2 bimodality
    W("\n## Q2 — is `object` the bimodal lane?\n")
    W("| lane | share rank=1 | share ≤10 | share ≤100 | share >1000 (miss) | "
      "NDCG@10 among hits |")
    W("|---|---|---|---|---|---|")
    for lane in LANES + (["single"] if sin else []):
        v = rows[f"lane: {lane}"][0] if lane in LANES else rows["single query"][0]
        hit = v[v > 0]
        W(f"| {lane} | {np.mean(v == 1):.4f} | {np.mean((v > 0) & (v <= 10)):.4f} | "
          f"{np.mean((v > 0) & (v <= 100)):.4f} | {np.mean(v == 0):.4f} | "
          f"{(np.mean([ndcg(r, 10) for r in hit]) if len(hit) else float('nan')):.4f} |")
    W("\nA lane is bimodal in the sense that matters here if it wins outright (rank 1) far more "
      "often than the others *and* misses far more often than the others — that is the shape "
      "that makes a rank-1-heavy reward worth more than a smooth one.\n")

    # ---------------- Q3 conditioning
    W("\n## Q3 — do the conditional lanes pay off where their cue is present?\n")
    import pandas as pd
    df = pd.read_csv(Path("/tmp/claude-1000/-home-ubuntu-Project/"
                          "bbf96907-d417-4883-9d1f-20e1aa1833bd/scratchpad/c4_test.csv"))
    qtext = dict(zip(df["qid"], df["query"]))
    W("| lane | cue | n | lane NDCG@10 | fused NDCG@10 | fused-without-this-lane | Δ |")
    W("|---|---|---|---|---|---|---|")
    for lane in ("persona", "constraint"):
        has = np.array([bool(CUE[lane].search(str(qtext.get(qid_order[i], ""))))
                        for i in range(n_rows)])
        wo = fuse_zmax(pnpz, precs, pos_of_qid, target_idx, set(LANES) - {lane})
        lv = rows[f"lane: {lane}"][0]
        for label, mask in (("present", has), ("absent", ~has)):
            if mask.sum() == 0:
                continue
            f_all = np.mean([ndcg(r, 10) for r in fused[mask]])
            f_wo = np.mean([ndcg(r, 10) for r in wo[mask]])
            W(f"| {lane} | {label} | {int(mask.sum())} | "
              f"{np.mean([ndcg(r, 10) for r in lv[mask]]):.4f} | {f_all:.4f} | {f_wo:.4f} | "
              f"{f_all - f_wo:+.4f} |")
    W("\nThe lane was designed on the claim that its cue is present in only part of the data "
      "(persona 26.8%, constraint ~18% negation / 12.5% compatibility / 5.1% material). If the "
      "`Δ` column is positive on *present* and ~0 on *absent*, the lane is doing the job it was "
      "specified for and a gate could skip it elsewhere; if it is flat across both, the lane is "
      "adding generic signal and the cue story is wrong.\n")

    # ---------------- length / format
    W("\n## Generation shape\n")
    W("| lane | parse | mean raw words | mean query words | p95 query words | truncated |")
    W("|---|---|---|---|---|---|")
    src = [("single", sin[0])] if sin else []
    src += [(l, [r for r in precs if r["lane"] == l]) for l in LANES]
    for lane, rs in src:
        qw = [r["query_words"] for r in rs if r["parsed"]]
        W(f"| {lane} | {np.mean([r['parsed'] for r in rs]):.3f} | "
          f"{np.mean([r['raw_words'] for r in rs]):.1f} | "
          f"{(np.mean(qw) if qw else float('nan')):.1f} | "
          f"{(np.percentile(qw, 95) if qw else float('nan')):.0f} | "
          f"{np.mean([r['truncated'] for r in rs]):.3f} |")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
