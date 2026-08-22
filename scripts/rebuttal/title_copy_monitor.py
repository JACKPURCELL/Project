"""Track the copy rate over GRPO steps, straight from the rollout dumps - no extra generation.

The naming SFT collapsed onto copying a title out of the prompt (58.3% of generations, 0.0% naming the
held-out target). The retrieval reward should punish that, since a copied title ranks its own item and
the target sits far away, so this reads the trainer's own rollout files and reports, per step, how
often the generated title is one already in the shopper's history. If the curve does not fall, the
reward is not enough to undo the supervised behaviour and the run should be stopped rather than
finished.
"""
from __future__ import annotations

import glob
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/Project")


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
        return " ".join(str(json.loads(m2.group(0)).get("query", "")).split())
    except Exception:  # noqa: BLE001
        m3 = re.search(r'"query"\s*:\s*"(.*?)"', blob, re.S)
        return " ".join((m3.group(1) if m3 else "").split())


def main() -> None:
    prefix = sys.argv[1] if len(sys.argv) > 1 else "b14"
    exp = sys.argv[2] if len(sys.argv) > 2 else "b14_title_grpo_400step"
    meta = pd.read_parquet(ROOT / f"data/processed/{prefix}_item_meta.parquet").set_index("item_id")
    cat_titles = {norm(t) for t in meta["title"].astype(str).to_dict().values() if t}

    files = sorted(glob.glob(str(ROOT / f"logs/grpo_{prefix}_title/rollouts/{exp}/*.jsonl")),
                   key=lambda p: int(Path(p).stem))
    print(f"{'step':>5} {'n':>6} {'抄历史':>8} {'真标题':>8} {'词数':>6}")
    for f in files:
        rows = [json.loads(l) for l in open(f) if l.strip()]
        if not rows:
            continue
        cp = real = n = 0
        wc = []
        for r in rows:
            inp = r.get("input") or r.get("prompt") or ""
            # the history block of the prompt carries "category | brand | title" lines
            hist = {norm(l.split("|", 2)[2]) for l in inp.split("\n")
                    if l.startswith("- ") and l.count("|") >= 2}
            for out in ([r["output"]] if isinstance(r.get("output"), str) else r.get("output", [])):
                q = norm(parse(out))
                if not q:
                    continue
                n += 1
                wc.append(len(q.split()))
                cp += q in hist
                real += q in cat_titles
        if n:
            print(f"{Path(f).stem:>5} {n:>6} {cp/n:>8.4f} {real/n:>8.4f} {np.mean(wc):>6.1f}")


if __name__ == "__main__":
    main()
