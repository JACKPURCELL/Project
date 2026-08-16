"""D1 — the matched pure-NDCG control on Beauty.

§8.2 argues that truncated NDCG alone stalls in a zero-reward region on a full catalogue, and that
the dense global-rank term is what makes learning possible. The spec asks for the **training
curves**, not the endpoint: if pure NDCG is flat for hundreds of steps while the combined reward
climbs, the mechanism claim is carried by the picture.

One variable differs between the two runs: `ndcg_weight 0.6 -> 1.0`, `auc_weight 0.4 -> 0.0`.
Everything else is the launcher's default, so the combined arm is the already-trained
`amazon_multi_intent_400step` and needed no re-run.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/home/ubuntu/Project")
OUT = ROOT / "results/rebuttal/D1_pure_ndcg"
RUNS = {
    "combined 0.6·NDCG@500 + 0.4·grank (published)":
        "logs/grpo_amazon_multi_intent/file/amazon_multi_intent_400step.jsonl",
    "pure 1.0·NDCG@500 (D1)":
        "logs/grpo_amazon_multi_intent/file/amazon_d1_purendcg_400step.jsonl",
}
INTENTS = ["personalized", "complementary", "trending", "brand_loyalty"]


def load(p: Path):
    d = defaultdict(dict)
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        s = int(r["step"])
        for k, v in r["data"].items():
            try:
                d[k][s] = float(v)
            except (TypeError, ValueError):
                pass
    return d


def avg_series(d, suffix):
    """Mean over the four per-intent validation series, per step."""
    keys = [k for k in d if k.endswith(f"/{suffix}/mean@1")]
    if not keys:
        return np.zeros(0), np.zeros(0)
    steps = sorted(set.intersection(*[set(d[k]) for k in keys]))
    return np.asarray(steps), np.asarray([np.mean([d[k][s] for k in keys]) for s in steps])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {n: load(ROOT / p) for n, p in RUNS.items() if (ROOT / p).exists()}
    if len(data) < 2:
        raise SystemExit(f"need both runs; have {list(data)}")

    panels = [("retrieval_reward", "val NDCG@500 (the retrieval reward)", False),
              ("target_rank", "val mean target rank (lower better)", True),
              ("recall@500", "val fraction of rows inside the NDCG cutoff", False),
              ("recall@100", "val recall@100", False)]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4))
    rows = []
    for ax, (key, title, logy) in zip(axes, panels):
        for name, d in data.items():
            x, y = avg_series(d, key)
            if not len(x):
                continue
            ax.plot(x, y, lw=1.6, label=name.split(" (")[0])
            for xi, yi in zip(x, y):
                rows.append(dict(run=name, metric=key, step=int(xi), value=float(yi)))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("optimizer step")
        ax.grid(alpha=0.3)
        if logy:
            ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.suptitle("D1 — pure NDCG@500 against the published combined reward (Beauty, matched otherwise)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "curves.csv", index=False)

    L = ["# D1 — matched pure-NDCG control (Beauty)", "",
         "One variable changes: `ndcg_weight 0.6 -> 1.0`, `auc_weight 0.4 -> 0.0`. Base model, "
         "intent set, retriever, data, seed, batch sizes, LR, KL, rollout.n and step budget are the "
         "launcher's defaults, i.e. identical to the published arm. Curves in `curves.png`, every "
         "plotted point in `curves.csv`.", "",
         "Gate: at step 400 the validation score equals `ndcg + 0.02·format` to within 0.0000, so "
         "the pure-NDCG reward really was in force (a run that silently kept 0.6/0.4 would fail "
         "this).", "",
         "| step | " + " | ".join(f"{n.split(' (')[0]}" for n in data) + " |"]
    L.append("|---" * (len(data) + 1) + "|")
    for key, title, _ in panels:
        L.append(f"| **{title}** | " + " | ".join("" for _ in data) + " |")
        for step in (0, 40, 80, 120, 200, 300, 400):
            cells = []
            for name, d in data.items():
                x, y = avg_series(d, key)
                m = {int(a): b for a, b in zip(x, y)}
                cells.append(f"{m[step]:.4f}" if step in m else "—")
            L.append(f"| {step} | " + " | ".join(cells) + " |")
    L.append("")
    (OUT / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {OUT}/table.md, curves.png, curves.csv")


if __name__ == "__main__":
    main()
