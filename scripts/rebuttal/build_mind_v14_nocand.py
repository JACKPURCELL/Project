"""Build the v14 no-candidate MIND datasets from the v7 ones.

v14 asks the model to infer a target it cannot see, instead of describing one from a visible list.
Only the *input* changes: `compute_score` reads `ground_truth["candidate_items"]`, so retrieval
still ranks inside the same impression pool against the same targets, and the reward file is not
touched. `reward_model`, `extra_info` and `data_source` are carried across verbatim.

The rows are rebuilt from v7's own parquet rather than re-run through the prep script, because the
exact flags that produced v7 (subcategory personalized, history cap) were not committed anywhere
and re-deriving them would risk silently changing the context as well as the template. Rebuilding
from the rendered prompt keeps every per-row context byte-identical by construction.

That is only safe if the context can be recovered exactly, so the recovery is the inverse of
`str.format` rather than a hand-written regex over block headers: the template is turned into a
match pattern by escaping its literal spans and replacing each `{field}` with a capture group. Each
row is then re-rendered through the *original* v2 template and compared with what it came from;
any row that does not round-trip byte-for-byte aborts the build. Nothing downstream has to trust
that the block boundaries were guessed right.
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

FIELDS = ("intent_label", "intent_objective", "long_term_history", "current_session",
          "trending_context", "zeitgeist_context", "candidate_news")


def template_to_regex(template: str) -> re.Pattern:
    """Exact inverse of `template.format(...)`.

    Literal spans are escaped (after undoubling `{{`/`}}`, which `.format` collapses) and each
    `{field}` becomes a non-greedy named group. Anchored at both ends so a partial match cannot
    pass silently.
    """
    out, last = [], 0
    for m in re.finditer(r"\{(\w+)\}", template):
        literal = template[last:m.start()].replace("{{", "{").replace("}}", "}")
        out.append(re.escape(literal))
        out.append(f"(?P<{m.group(1)}>.*?)")
        last = m.end()
    out.append(re.escape(template[last:].replace("{{", "{").replace("}}", "}")))
    return re.compile("".join(out) + r"\Z", re.S)


V2_RE = template_to_regex(P.USER_TEMPLATE_V2)

SYS_TO_INTENT = {v: k for k, v in P.SYSTEM_PROMPTS.items()}
SYS_TO_INTENT[P.SINGLE_SYSTEM_PROMPT] = "single"
SYS_TO_INTENT[P.SINGLE_MULTI_SYSTEM_PROMPT] = "single_multi"


def convert(prompt) -> tuple[list[dict], str]:
    msgs = [dict(m) for m in prompt]
    system, user = msgs[0]["content"], msgs[-1]["content"]
    kind = SYS_TO_INTENT.get(system)
    if kind is None:
        raise SystemExit("unrecognised system prompt — v7 data does not use the v2 prompt set")
    m = V2_RE.match(user)
    if m is None:
        raise SystemExit("user message does not match USER_TEMPLATE_V2")
    f = m.groupdict()
    # Round-trip against the template this row actually came from. `or "none"` is how the original
    # builder wrote empty blocks, so an empty block round-trips as "none" on both sides.
    if P.USER_TEMPLATE_V2.format(**f) != user:
        raise SystemExit("round-trip mismatch — context recovery is not lossless")
    ctx = {k: f[k] for k in ("long_term_history", "current_session",
                             "trending_context", "zeitgeist_context")}
    if kind == "single":
        return P.build_single_messages_v14(**ctx), kind
    if kind == "single_multi":
        return P.build_single_multi_messages_v14(**ctx), kind
    return P.build_messages_v14(intent=kind, **ctx), kind


def context_of(prompt) -> dict:
    m = V2_RE.match([dict(x) for x in prompt][-1]["content"])
    if m is None:
        raise SystemExit("user message does not match USER_TEMPLATE_V2")
    f = m.groupdict()
    return {k: f[k] for k in ("long_term_history", "current_session",
                              "trending_context", "zeitgeist_context")}


def load(name: str, split: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / "data/processed" / name / f"{split}-*.parquet")))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["imp"] = df["extra_info"].apply(lambda e: str(e["impression_id"]))
    return df


def build_single(src: str, single_src: str, out: Path, multi: bool) -> None:
    """The single-query arm on v7's context.

    The existing single-query set cannot be used as-is: it predates v7's history cap, so its
    LONG-TERM CLICK HISTORY differs on ~18% of shared impressions, and that difference would ride
    along inside any decomposition margin computed against it. So the *context* is taken from v7
    and only the ground truth is taken from the single set — which is the part that has to come
    from there, since a single query targets the union of the impression's clicks while each
    per-intent row targets only the clicks that intent's rule claims (1,880 of 12,292 test
    impressions have intent rows that disagree about the target set).

    Restricting to impressions present in both is deliberate: it makes the two arms cover the same
    impressions, which the old pairing did not guarantee.
    """
    for split in ("train", "val", "valid", "test"):
        v7, sq = load(src, split), load(single_src, split)
        if v7.empty or sq.empty:
            continue
        ctx = v7.drop_duplicates("imp").set_index("imp")["prompt"].map(context_of)
        df = sq[sq["imp"].isin(set(ctx.index))].drop_duplicates("imp").reset_index(drop=True)
        df["prompt"] = [build_single_messages_v14_from(ctx[i], multi) for i in df["imp"]]
        df = df.drop(columns=["imp"])
        name = f"{'val' if split in ('val', 'valid') else split}-00000.parquet"
        df.to_parquet(out / name, index=False)
        print(f"  {name:<22} {len(df):>7,} rows (of {len(sq):,} single / {v7['imp'].nunique():,} "
              f"v7 impressions) | {len(df['prompt'].iloc[0][-1]['content']):,} chars", flush=True)


def build_single_messages_v14_from(ctx: dict, multi: bool) -> list[dict]:
    """`multi=True` is the arm the v7 side actually has trained.

    v7's only completed single-query MIND run is `mind_single_query_multi_400step`, which uses the
    multi-intent-aware prompt (one query folding all four intents in) — `mind_single_query_400step`
    stopped at step 20. So a v14 single arm built on the *plain* prompt has nothing on the v7 side
    to be compared against, and since the plain prompt is the weaker of the two, using it would
    inflate v14's decomposition margin in exactly the direction the ablation is testing.
    """
    return (P.build_single_multi_messages_v14(**ctx) if multi
            else P.build_single_messages_v14(**ctx))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="v7 dataset directory name under data/processed")
    ap.add_argument("--out", required=True, help="output directory name under data/processed")
    ap.add_argument("--single-from", default=None,
                    help="build the single-query arm instead: ground truth from this dataset, "
                         "context from --src")
    ap.add_argument("--multi-intent", action="store_true",
                    help="use the multi-intent-aware single prompt (matches v7's only trained "
                         "single arm) rather than the plain one")
    a = ap.parse_args()
    src, out = ROOT / "data/processed" / a.src, ROOT / "data/processed" / a.out
    out.mkdir(parents=True, exist_ok=True)

    if a.single_from:
        build_single(a.src, a.single_from, out, a.multi_intent)
        print(f"wrote {out}")
        return

    for split in ("train", "val", "valid", "test"):
        files = sorted(glob.glob(str(src / f"{split}-*.parquet")))
        if not files:
            continue
        for f in files:
            df = pd.read_parquet(f)
            converted = [convert(p) for p in df["prompt"]]
            df["prompt"] = [c[0] for c in converted]
            name = Path(f).name
            df.to_parquet(out / name, index=False)
            kinds = pd.Series([c[1] for c in converted]).value_counts().to_dict()
            before = len(list(pd.read_parquet(f)["prompt"].iloc[0])[-1]["content"])
            after = len(df["prompt"].iloc[0][-1]["content"])
            print(f"  {name:<22} {len(df):>7,} rows | {before:,} -> {after:,} chars | {kinds}",
                  flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
