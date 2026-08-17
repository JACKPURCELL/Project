"""Simulate a cold-start user by truncating what the model is shown, not who is in the test set.

Real cold-start users are absent from the source data rather than filtered out by us: the Amazon
Reviews 2023 benchmark ships a `5core` variant, so every user has at least five interactions and
the shortest history in our test sets is three. Recovering genuinely new users would mean leaving
the official split, which is what every published number we compare against is computed on.

So the evidence is built the other way round, and the controlled version is the more informative
one anyway. The rows, the targets and the gold intent labels are held fixed and only the visible
history is cut to its last `k` entries. Observational cold-start confounds two things — the user
has few interactions, and users with few interactions buy different things — while this isolates
the first. It also gives a curve over `k` rather than a single cold/warm split.

`RECENT PURCHASES` is always exactly the last three lines of `PURCHASE HISTORY` (checked: 200/200
rows, fully contained, never disjoint), so truncating to `k` means the history keeps its last `k`
entries and recent keeps the last `min(3, k)` of those. Nothing else in the prompt is touched.

The intent label is deliberately *not* recomputed. A row labelled brand-loyalty whose truncated
history no longer shows that brand is exactly the case of interest: the behaviour is still what it
was, and the model simply has less evidence for it. Recomputing labels would change which rows
exist and break the pairing that makes the k-curve readable.
"""
from __future__ import annotations

import argparse
import glob
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path("/home/ubuntu/Project")
HIST = re.compile(r"(\[PURCHASE HISTORY\]\n[^\n]*\n)(.*?)(\n\[RECENT PURCHASES\]\n[^\n]*\n)(.*?)(\n\[TRENDING)",
                  re.S)


def truncate(user_msg: str, k: int) -> str:
    m = HIST.search(user_msg)
    if m is None:
        raise SystemExit("prompt does not have the expected history blocks")
    h_head, h_body, r_head, r_body, tail = m.groups()
    lines = [x for x in h_body.split("\n") if x.strip()]
    keep = lines[-k:] if k > 0 else []
    rec = keep[-3:]
    new = h_head + ("\n".join(keep) if keep else "none") + \
        r_head + ("\n".join(rec) if rec else "none") + tail
    return user_msg[:m.start()] + new + user_msg[m.end():]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--k", type=int, required=True, help="visible history entries")
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()

    for kind in ("multi_intent", "single_query"):
        src = ROOT / f"data/processed/{a.prefix}_{kind}"
        dst = ROOT / f"data/processed/{a.out_prefix}_{kind}"
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted(glob.glob(str(src / "test-*.parquet")))
        if not files:
            raise SystemExit(f"no test parquet under {src}")
        for f in files:
            df = pd.read_parquet(f)
            out = []
            for p in df["prompt"]:
                msgs = [dict(x) for x in p]
                msgs[-1]["content"] = truncate(msgs[-1]["content"], a.k)
                out.append(msgs)
            df["prompt"] = out
            df.to_parquet(dst / Path(f).name, index=False)
        # the evals glob for val/train in some paths; give them the same shape
        for extra in ("val", "valid"):
            for f in sorted(glob.glob(str(src / f"{extra}-*.parquet")))[:1]:
                shutil.copy(f, dst / Path(f).name)
        n = sum(len(pd.read_parquet(x)) for x in glob.glob(str(dst / "test-*.parquet")))
        print(f"  {a.out_prefix}_{kind}: {n:,} rows, history truncated to {a.k}", flush=True)


if __name__ == "__main__":
    main()
