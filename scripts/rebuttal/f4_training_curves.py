"""F4 — training curves for the appendix, drawn from the file logger. No GPU, no re-run.

Per task and per intent: reward, retrieval reward (NDCG), the rank/AUC term, format validity,
parse success and response length against optimizer step. The response-length and format panels
are not decoration — they are where E1's single-query collapse is visible.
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
OUT = ROOT / "results/rebuttal/F4_curves"

RUNS = {
    "beauty INTENT-Q": "logs/grpo_amazon_multi_intent/file/amazon_multi_intent_400step.jsonl",
    "beauty single-query": "logs/grpo_amazon_multi_intent/file/amazon_single_query_multi_400step.jsonl",
    "mind INTENT-Q (v7)": "logs/grpo_mind_candidate_aware/file/mind_candidate_aware_intent_next1_v7_subcat_400step.jsonl",
    "mind single-query": "logs/grpo_mind_candidate_aware/file/mind_single_query_multi_400step.jsonl",
    "esci INTENT-Q": "logs/grpo_esci_multi_intent/file/esci_multi_intent_400step.jsonl",
    "esci single-query": "logs/grpo_esci_multi_intent/file/esci_single_query_400step.jsonl",
}

# metric suffix -> (panel title, whether it is a per-intent validation metric)
PANELS = [
    ("critic/score/mean", "train reward", False),
    ("response_length/mean", "response length (tokens)", False),
    ("retrieval_reward", "val NDCG (retrieval reward)", True),
    ("format_reward", "val format validity", True),
    ("parse_success", "val parse success", True),
    ("target_rank", "val mean target rank", True),
]


def load(path: Path):
    steps, data = [], defaultdict(dict)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        s = int(r["step"])
        steps.append(s)
        for k, v in r["data"].items():
            try:
                data[k][s] = float(v)
            except (TypeError, ValueError):
                pass
    return sorted(set(steps)), data


def series(data, suffix, per_intent):
    """{label: (steps, values)} for one panel."""
    out = {}
    for k, v in data.items():
        if per_intent:
            if not k.startswith("val-aux/") or not k.endswith(f"/{suffix}/mean@1"):
                continue
            lab = k.split("/")[1].split("_")[-1] if "_" in k.split("/")[1] else k.split("/")[1]
            lab = k.split("/")[1]
        else:
            if k != suffix:
                continue
            lab = suffix
        ks = sorted(v)
        out[lab] = (np.asarray(ks), np.asarray([v[s] for s in ks]))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, rel in RUNS.items():
        p = ROOT / rel
        if not p.exists():
            print(f"skip {name}: no log")
            continue
        _steps, data = load(p)
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        fig.suptitle(f"{name} — GRPO training curves", fontsize=13)
        for ax, (key, title, per_intent) in zip(axes.ravel(), PANELS):
            ss = series(data, key, per_intent)
            for lab, (x, y) in sorted(ss.items()):
                short = lab.split("_")[-1] if per_intent else lab
                ax.plot(x, y, lw=1.2, label=short)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("step")
            ax.grid(alpha=0.3)
            if key == "target_rank":
                ax.set_yscale("log")
            if len(ss) > 1:
                ax.legend(fontsize=7)
        fig.tight_layout()
        fn = OUT / f"{name.replace(' ', '_').replace('(', '').replace(')', '')}.png"
        fig.savefig(fn, dpi=120)
        plt.close(fig)
        print(f"wrote {fn}")

        # a machine-readable dump of the same series
        for key, title, per_intent in PANELS:
            for lab, (x, y) in series(data, key, per_intent).items():
                for xi, yi in zip(x, y):
                    rows.append(dict(run=name, metric=key, series=lab, step=int(xi), value=float(yi)))
    pd.DataFrame(rows).to_csv(OUT / "curves.csv", index=False)

    # --- the E1 headline, in numbers rather than a picture ---------------------------
    L = ["# F4 — training curves", "",
         "PNGs per run in this directory; every plotted point is also in `curves.csv`.", "",
         "## Response length and format validity, which is where E1 lives", "",
         "| run | step | response length (mean) | val format validity | val parse success |",
         "|---|---|---|---|---|"]
    for name, rel in RUNS.items():
        p = ROOT / rel
        if not p.exists():
            continue
        _s, data = load(p)
        rl = data.get("response_length/mean", {})
        fm = {k: v for k, v in data.items() if k.endswith("/format_reward/mean@1")}
        ps = {k: v for k, v in data.items() if k.endswith("/parse_success/mean@1")}
        for step in (0, 100, 200, 240, 300, 400):
            if step not in rl:
                continue
            f = np.mean([v[step] for v in fm.values() if step in v]) if fm else float("nan")
            q = np.mean([v[step] for v in ps.values() if step in v]) if ps else float("nan")
            L.append(f"| {name} | {step} | {rl[step]:.0f} | {f:.3f} | {q:.3f} |")
    (OUT / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
