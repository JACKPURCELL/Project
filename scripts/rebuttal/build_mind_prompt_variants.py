"""Prompt variants for MIND, built by rewriting the rendered test prompts in place.

The gap to Sonnet is not spread evenly: Exploratory is $-0.050$ behind and Zeitgeist $-0.033$,
while Personalized and Trending are level. Parse rates rule out a formatting cause on those two
lanes (1.000 and 0.986), and the failures are not vague queries — they are confident descriptions
of the wrong story. So each variant targets one specific mechanism, and each is testable zero-shot
on the v7 checkpoint before any retraining is considered.

  noreader  Forbid any reference to the reader. Training tripled the rate of trailing "aligning
            with the user's prior interest in ..." clauses (Personalized 11%->50%, Zeitgeist
            40%->78%), and inside the trained model the queries without such a clause score higher
            on three of four lanes. That is correlational, which is exactly why it needs an A/B.

  hedge     For a lane whose target is genuinely uncertain, describe what the two or three most
            plausible candidates share instead of committing to one. The reward is NDCG/AUC over a
            ~36-article pool, so a description that covers a small neighbourhood has better
            expected rank than one that bets everything on a single article and misses.

  entity    Require the description to lead with the concrete named entities and the event, and to
            put topic and category words after them. News retrieval over titles is entity-driven,
            and several failing queries bury the entity behind a subordinate clause.

Only the system prompt and the requirements block change; every context block is copied verbatim,
so a variant differs from the baseline by prompt text alone.
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/home/ubuntu/Project")
sys.path.insert(0, str(ROOT / "src"))
import mind_candidate_aware_intent_prompt as P  # noqa: E402

RULES = {
    "noreader": (
        "- The description must not refer to the reader at all. Do not write \"the user\", "
        "\"the reader\", \"aligning with\", \"matching their interest\", or any clause explaining "
        "why this story suits them. Describe only the news content itself, the way the article's "
        "own summary would."
    ),
    "hedge": (
        "- If two or three candidates are near-equally plausible for this intent, do not gamble on "
        "one. Describe what those candidates share: the common event, entities and angle. Commit to "
        "a single story only when it is clearly the most likely one."
    ),
    "entity": (
        "- Open with the concrete named entities and the event itself: the people, organizations, "
        "places, teams or products the article is about. Topic and category words come after them, "
        "not before. Do not open with a generic noun phrase or a subordinate clause."
    ),
}
REQ_MARK = "[RETRIEVAL DESCRIPTION REQUIREMENTS]"
OUT_MARK = "\n[OUTPUT]"


def patch_user(user: str, rule: str) -> str:
    i = user.index(REQ_MARK)
    j = user.index(OUT_MARK, i)
    return user[:j] + "\n" + rule + user[j:]


def patch_system(system: str, variant: str) -> str:
    if variant != "noreader":
        return system
    # The system prompt's own "describe the target news content itself" line is where the register
    # is set, so the prohibition is repeated there rather than only in the requirements.
    return system.replace(
        "describe the target news content itself.",
        "describe the target news content itself, with no mention of the reader.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(RULES))
    ap.add_argument("--src", default="mind_candidate_aware_intent_next1_v7")
    a = ap.parse_args()
    out = ROOT / f"data/processed/_promptv_{a.variant}"
    out.mkdir(parents=True, exist_ok=True)
    rule = RULES[a.variant]
    for f in sorted(glob.glob(str(ROOT / f"data/processed/{a.src}/test-*.parquet"))):
        df = pd.read_parquet(f)
        new = []
        for p in df["prompt"]:
            m = [dict(x) for x in p]
            m[0]["content"] = patch_system(m[0]["content"], a.variant)
            m[-1]["content"] = patch_user(m[-1]["content"], rule)
            new.append(m)
        df["prompt"] = new
        df.to_parquet(out / Path(f).name, index=False)
    n = sum(len(pd.read_parquet(x)) for x in glob.glob(str(out / "test-*.parquet")))
    print(f"{a.variant}: {n:,} rows -> {out}")


if __name__ == "__main__":
    main()
