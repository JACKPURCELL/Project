"""Re-prompt an existing multi-intent training set as the taxonomy-free MultiQuery arm.

Same rows, same targets, same order, same count — only the prompt changes: instead of naming one
intent and asking for that lane's query, it asks for m queries covering m different aspects and
never names an intent (the G4 control's taxonomy-free wording, with the line-delimited output contract of common.build_multiquery_messages). Keeping
the row set identical is what makes "same training samples, same GRPO steps" literally true; a row
whose purchase fired several rules therefore still appears several times, exactly as it does for
the labelled arm.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
sys.path.insert(0, str(ROOT / "src"))
import common as C          # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="existing balanced dataset directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="amazon")
    ap.add_argument("--m", type=int, default=4)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        fs = sorted(glob.glob(f"{a.src}/{split}-*.parquet"))
        if not fs:
            print(f"{split}: none"); continue
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        d["prompt"] = [C.build_multiquery_messages(a.task, d.iloc[i], a.m) for i in range(len(d))]
        d["data_source"] = f"{a.task}_multiquery"
        d.to_parquet(out / f"{split}-00000.parquet", index=False)
        n_uniq = d["reward_model"].map(lambda g: str(g)).nunique()
        print(f"{split}: {len(d):,} rows ({n_uniq:,} distinct targets)")
        if split == "train":
            print("  system head:", d.iloc[0]["prompt"][0]["content"][:90].replace("\n", " "))


if __name__ == "__main__":
    main()
