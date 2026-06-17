"""Render presentation-ready JOINT SFT examples to reports/sft_examples.md.

Each example is one joint row (one user-moment) rendered with the exact pipeline functions:
one prompt listing all intents, one labeled query per intent. Covers:
  1. H1 multi-intent  — a moment with all four intents live
  2. H2 session-shift — profile dominant category != session category (situation only)
  3. H2 cold-start    — profile truncated to 'none' -> queries lean on session
  4. Exploratory spotlight — the Exploratory query stepping outside the usual

Run: python src/show_sft_examples.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (  # noqa: E402
    build_joint_completion,
    build_joint_prompt,
    load_config,
    load_news_lookups,
    ppath,
    render_profile,
    render_session,
)

SRC = ["personalized", "exploratory", "trending", "zeitgeist"]


def main() -> None:
    cfg = load_config()
    render_mode = cfg["profile"]["render"]
    df = pd.read_parquet(ppath(cfg["paths"]["sft_pseudo_queries_parquet"]))
    nm = pd.read_parquet(ppath(cfg["paths"]["news_meta_parquet"]))
    lk = load_news_lookups(nm)
    title_of, cat_of = lk["title_of"], lk["cat_of"]
    rich = df[df["profile_nl"].fillna("").str.len() > 0]   # pilot users with a real profile

    out: list[str] = []
    w = out.append

    def prof_dict(r):
        return {"interests": r.get("profile_interests"),
                "profile_summary": r.get("profile_summary", ""),
                "profile_nl": r.get("profile_nl", "")}

    LABEL = {"personalized": "Personalized", "exploratory": "Exploratory",
             "trending": "Trending", "zeitgeist": "Zeitgeist"}

    def cats(ids, k=4):
        return [cat_of.get(n, "?") for n in list(ids)[:k]]

    def gt_lines(ids, k=3):
        """Render the real held-out clicks as '[category] "title"' lines (the ground truth)."""
        out, seen = [], set()
        for nid in list(ids):
            if nid in seen:
                continue
            seen.add(nid)
            t = title_of.get(nid)
            if t:
                out.append(f'[{cat_of.get(nid, "?")}] "{t}"')
            if len(out) >= k:
                break
        return out

    def block(r, title, note, highlight=()):
        """highlight = sources whose query line is the point of this example -> bolded + ◄."""
        prompt = build_joint_prompt(render_profile(prof_dict(r), render_mode),
                                    render_session(list(r["session_items"]), title_of, cat_of),
                                    r.get("context_text", ""), SRC)
        w(f"## {title}")
        w(f"*{note}*")
        w("")
        w("**PROMPT**")
        w("```")
        w(prompt)
        w("```")
        # GROUND TRUTH: the real held-out clicks the supervision comes from. Each query is
        # reverse-constructed from these clicks' CATEGORIES (never their titles).
        w("**GROUND TRUTH — the user's real held-out click(s) this moment** *(the behavioral signal; "
          "the query is built from the click's category, never its title)*")
        w("")
        any_gt = False
        for s in SRC:
            gts = gt_lines(r.get(f"target_{s}", []))
            if not gts:
                continue
            any_gt = True
            bold = s in highlight
            head = f"**{LABEL[s]}**" if bold else LABEL[s]
            w(f"- {head} → real click: " + "; ".join(gts) + ("  ◄" if bold else ""))
        if not any_gt:
            w("- *(synthetic cold-start: no real impression; target = the user's later real clicks)*")
        w("")
        # completion rendered as markdown (NOT a code fence) so the key intent can be **bold**
        w("**TARGET (what the model learns to output) — four queries, one per intent** "
          "*(the intent this example is about is **bold**)*")
        w("")
        for s in SRC:
            line = f"{LABEL[s]}: {r[f'query_{s}']}"
            if s in highlight:
                w(f"- **{line}**  ◄")
            else:
                w(f"- {line}")
        w("")
        present = [s for s in SRC if len(r.get(f"target_{s}", []))]
        w(f"*intents with a real held-out target here: {present or ['(synthetic cold-start: personalized)']}*")
        w("")

    w("# SFT Training Examples — JOINT interface (real MIND-small data)")
    w("")
    w("> Every sample is **one user-moment**: the prompt lists all four intents in `[INTENT]`, and "
      "the target is **one query per intent** (one policy → four queries each pass, matching the "
      "proposal). PROFILE is the LLM-summarized profile (pilot users). Each query is built from the "
      "held-out click's **categories** (never its title), so SFT teaches the *interface*, not "
      "'whom to trust' — that is left to RL. Queries for intents without a held-out target this "
      "moment are still produced (the model must emit four) but are not recall-validated.")
    w("")

    # 1. H1 — a moment with all four intents live
    cand = rich[(rich[[f"target_{s}" for s in SRC]].map(len) > 0).all(axis=1)]
    cand = cand[cand["context_text"].fillna("").str.len() > 0]
    if len(cand):
        r = cand.iloc[0].to_dict()
        block(r, "1. H1 — one user, one moment → four queries",
              f"user `{r['user_id']}`: all four intents have a real held-out click here. "
              f"One prompt yields four differently-framed queries — the Exploratory one steps "
              f"outside the profile, which a single-objective model would erase. "
              f"**Note:** a single click can qualify for several intents (an *allow-overlap* "
              f"target rule), so the ground-truth clicks below overlap; source distinctiveness "
              f"comes from the **queries**, not from mutually exclusive targets.",
              highlight=("exploratory",))

    # 2. H2 session-shift (clean: profile dom cat disjoint from a single-category session)
    sh = rich[rich.sample_kind == "session_shift"]
    pick = None
    for r in sh.itertuples(index=False):
        rd = r._asdict()
        sc = [cat_of.get(n) for n in rd["session_items"] if cat_of.get(n)]
        pc = Counter(cat_of.get(n) for n in rd["profile_history"] if cat_of.get(n))
        if not sc or not pc or sum(pc.values()) < 8:
            continue
        pdom, pn = pc.most_common(1)[0]
        if len(set(sc)) == 1 and pdom != sc[0] and pn / sum(pc.values()) >= 0.5:
            pick = rd
            break
    if pick:
        pc = Counter(cat_of.get(n) for n in pick["profile_history"] if cat_of.get(n))
        sc = [cat_of.get(n) for n in pick["session_items"] if cat_of.get(n)]
        block(pick, "2. H2 — session-shift (situation, not a trust label)",
              f"user `{pick['user_id']}`: long-term profile is **{pc.most_common(1)[0][0]}**-heavy, "
              f"but this session is all **{sc[0]}**. Note no `<trust>` marker — the situation is in "
              f"the data; the model learns the regularity, RL learns the down-weighting.",
              highlight=("personalized",))

    # 3. H2 cold-start (synthetic; profile -> 'none')
    cs = df[df.sample_kind == "cold_start"]
    pick = None
    for r in cs.itertuples(index=False):
        rd = r._asdict()
        sc = [cat_of.get(n) for n in rd["session_items"] if cat_of.get(n)]
        if sc and len(set(sc)) == 1:
            pick = rd
            break
    if pick:
        sc = [cat_of.get(n) for n in pick["session_items"] if cat_of.get(n)]
        block(pick, "3. H2 — cold-start (profile truncated → lean on session)",
              f"user `{pick['user_id']}`, history truncated to the first "
              f"{cfg['conflict']['coldstart_keep_first_n']} clicks so PROFILE is empty. With no profile, "
              f"the Personalized query can only reflect the session (**{sc[0]}**) — forced by the "
              f"situation, not labeled.",
              highlight=("personalized",))

    # 4. Exploratory spotlight
    ex = rich[(rich["target_exploratory"].map(len) > 0) & (rich.sample_kind == "continuation")]
    pick = None
    for r in ex.itertuples(index=False):
        rd = r._asdict()
        tc = cats(rd["target_exploratory"])
        prof_cats = set(c for c, _ in Counter(cat_of.get(n) for n in rd["profile_history"] if cat_of.get(n)).most_common(5))
        if tc and len(set(tc)) == 1 and tc[0] not in prof_cats:
            pick = rd
            break
    if pick:
        block(pick, "4. Exploratory spotlight — stepping outside the usual",
              f"user `{pick['user_id']}`: the Exploratory target is **{cats(pick['target_exploratory'])[0]}**, "
              f"outside the profile's top categories — the Exploratory query reaches beyond established taste "
              f"while the other three stay on-profile.",
              highlight=("exploratory",))

    report = "\n".join(out) + "\n"
    out_path = ppath("reports") / "sft_examples.md"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(report)
    print(report)
    print(f"\nwritten -> {out_path}")


if __name__ == "__main__":
    main()
