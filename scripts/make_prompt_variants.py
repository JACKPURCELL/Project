"""Write MIND test parquets with an extra requirement line, for a zero-shot prompt A/B.

The concat study says a bare list of history keywords appended to the query is worth +0.0254 held
out on MIND, and plan B spends a verl patch and a training run teaching the policy to produce it.
Before keeping that machinery, it is worth knowing how much of it a sentence in the prompt buys --
zero-shot, no training.

The current requirements block already asks for entities ("state the actual topics, events, people,
places, and organizations") and already says to ground them in the history. What it also does is
demand *coherent prose* "the way a news article reads" and forbid bullet lists, which is precisely
the form the concat study found effective. So the two variants separate those:

    prose   keep the prose requirement, but demand the history's recurring entity names verbatim
            rather than paraphrased -- tests whether verbatim carry-over is the active ingredient
    append  explicitly append a trailing list of salient history entities -- the closest prompt-only
            analogue of what concat does

Both are additive: one line inserted into [RETRIEVAL DESCRIPTION REQUIREMENTS], nothing removed, so
the baseline parquet and these differ by exactly that line.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

ANCHOR = "- Do not output candidate numbers"

LINES = {
    "prose": ("- When the history or session names a specific entity (a person, organisation, place, "
              "team, product, or event), reuse that exact name verbatim in the description rather "
              "than paraphrasing or generalising it.\n"),
    "append": ("- After the description, append the entity names that recur most in the reader's "
               "history and session: proper nouns only, space-separated, at most 15 of them, no "
               "punctuation or commentary. They are part of the same query string.\n"),
    # The impression pool is in the prompt in this candidate-aware setting, so drawing terms from it
    # is legal. It is also *not* the pool-selection study already on file
    # (reports/fusion/POOLSELECT_mind.md), which picked 1 or 3 candidates by a fixed rule and pasted
    # their titles: every such rule lost to plain history keywords (best +0.0048 against kw-15's
    # +0.0098) because committing to a wrong candidate is a variance amplifier. Here the model
    # chooses which candidate wording to echo, and commits to none.
    #
    # Worth watching for: NDCG ranks the target *within* this pool, so terms drawn evenly from the
    # whole pool pull every candidate toward the query equally and change no ordering. Any gain has
    # to come from the model preferring some candidates' wording over others.
    "pool": ("- The candidate list is the search space for this query. Where a candidate uses a "
             "specific name for a person, organisation, place, team, or event, reuse that exact "
             "wording in your description instead of a generic paraphrase.\n"),
}


def patch(messages, line: str):
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "user" and ANCHOR in m.get("content", ""):
            m["content"] = m["content"].replace(ANCHOR, line + ANCHOR, 1)
        out.append(m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(LINES))
    ap.add_argument("--src", default="data/processed/mind_candidate_aware_intent_next1_v7")
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()

    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    line = LINES[args.variant]
    n_patched = n_rows = 0
    for p in sorted(glob.glob(f"{args.src}/test-*.parquet")):
        df = pd.read_parquet(p)
        before = df["prompt"].map(lambda ms: any(ANCHOR in m.get("content", "") for m in ms)).sum()
        df["prompt"] = df["prompt"].map(lambda ms: patch(ms, line))
        n_patched += int(before); n_rows += len(df)
        df.to_parquet(dst / Path(p).name)
    print(f"{args.variant}: {n_patched}/{n_rows} rows patched -> {dst}")
    if n_patched != n_rows:
        raise SystemExit("anchor line missing on some rows -- the requirements block is not uniform")


if __name__ == "__main__":
    main()
