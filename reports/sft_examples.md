# SFT Data(Multi-Intent Query Generation)

## Discussion points 

**1. Sanity-check the worked example (below).** Does the input → four-query mapping match
expectations? Are the four intents clearly *different*, and does each query plausibly retrieve
its ground-truth click? Anything that looks off / too generic / wrong granularity?

**2. The special example types we deliberately construct.** Natural logs are ~majority
"continuation" (profile and session agree). To teach H2, we inject conflict/missing-profile
situations on purpose. Three buckets (current pipeline shares on MIND-small in parentheses):

| Type | What it is | Why it exists | Share |
|---|---|---|---|
| **Continuation** | profile and session agree; the next click continues established taste | the baseline majority | ~65% |
| **Session-shift** *(profile↔session balance)* | profile's dominant category **≠** the session's categories (taste is shifting that week) | H2: the conflict case — is the profile still reliable? | ~23% |
| **Cold-start** | PROFILE truncated to the first 1–3 clicks → near-empty profile | H2: the *missing* case — no profile to lean on, must use session | ~12% (synthesized) |

> All three are **situations only** — no `<trust>` label. We make sure the SFT set *contains*
> conflict, but the "trust profile or session?" decision is left to RL.

**3. Open design choice — how many queries per intent? (please weigh in)**

- **Option A — dynamic allocation:** let the policy decide *how many* queries each intent gets
  based on the moment (breaking-news week → fewer Personalized, more Zeitgeist).
  - *Pro:* matches real demand; "judge reliability → allocate effort" is a natural extension of H2.
- **Option B — equal / fixed per intent (current build):** exactly one query per intent, always
  four.
  - *Pro:* simple; every intent is always covered (no collapse); clean per-source recall eval;
    easy credit assignment for RL.
  - *Con:* spends equal budget even when an intent is irrelevant that moment (e.g. Zeitgeist on a
    quiet day) — but it still emits a (weaker) query rather than nothing.

**4. Why the `[INTENT]` token is necessary.** In joint generation the model tends to drift toward
the **dominant** intent and under-produce the non-dominant ones (Exploratory, Zeitgeist) — exactly
the *source-collapse* failure we set out to fix. Listing the intents explicitly in `[INTENT]` is a
**checklist that forces coverage**: it stops the model from "forgetting" that we require several
specific intent types, and it lets the caller specify *which* intents to serve. (It is an **input**
field the caller sets — not something the model decodes — so it can't collapse it away.)

---

# Worked Example — one prompt → four intents (illustrative)

> **Illustrative example**. It uses the real MIND
> structure — real category taxonomy and the real Nov-2019 event window — to show the
> supervision chain clearly. Queries are reverse-constructed from each click's *category /
> sub-category*, **never its title** (anti reward-hacking). Two granularities are shown,
> controlled by a caller-set diversity token `<div>`. Model not trained.

## The setup

A long-time **sports** reader who, **this week** (Nov 2019), has started clicking on breaking
news — a school shooting, the impeachment hearings. Their long-term profile says *sports*; their
current session says *current events*. At this single moment we ask the policy for **all four
intents at once**.

## INPUT — one joint prompt

```
[PROFILE]
INTERESTS: NFL football, NBA basketball, soccer, sports analysis
SUMMARY: A dedicated sports fan who follows pro football, basketball, and soccer.

[SESSION]
- [news] Santa Clarita high-school shooting: what we know
- [news] Impeachment hearings: live updates
- [news] Veterans Day events across the country

[CONTEXT]
TRENDING: Top trending categories: news, tv, sports. Trending stories: "Rip Taylor dies at 84"; ...
ZEITGEIST: Burst events today: Santa Clarita shooting (12x); impeachment hearing (8x); Veterans Day (5x)

[INTENT] Personalized, Exploratory, Trending, Zeitgeist
[DIV] <div:0.8>   ← caller-set diversity knob (0.8 = broad, 0.2 = focused)
```

## The four potential ground truths → the four queries

Each intent has its own **real held-out click** (the behavioral signal). The policy emits
**one query per intent**, built from that click's **category** — never its title. We show two
granularities of the *same* query, controlled by a caller-set **diversity token `<div:d>`**:

- **`<div:0.8>` — broad** (high retrieval diversity / ILD): a wide, category-level query.
- **`<div:0.2>` — focused** (low ILD): a tighter, sub-category-level query.

| Intent | Potential ground-truth click | `<div:0.8>` broad query | `<div:0.2>` focused query |
|---|---|---|---|
| **Personalized** | `[sports / football_nfl]` "NFL Week 11: Ravens dismantle the Texans" | `the latest sports coverage` | `NFL football game recaps and analysis` |
| **Exploratory** | `[health / wellness]` "A simple habit that improves sleep, backed by science" | `discover health and wellness beyond my usual reading` | `science-backed sleep and wellness habits` |
| **Trending** | `[tv / celebrity]` "Rip Taylor, beloved comedian, dies at 84" | `what everyone is reading in entertainment` | `celebrity obituaries and tributes today` |
| **Zeitgeist** ◄ | `[news / newscrime]` "Santa Clarita shooting: a follow-up on the victims" | **`breaking news developments happening now`** | **`breaking crime and public-safety updates`** |

> **What `<div>` does:** the same intent, same input — only the diversity knob changes. High
> `<div>` casts a wide net (good coverage); low `<div>` narrows to a specific slice (good
> precision). One trained policy sweeps the whole relevance–diversity frontier at inference, **no
> retraining per setting**. Both columns stay at the category / sub-category level — the query
> never names the specific entity ("Santa Clarita"), which would leak the answer and invite
> reward-hacking.
>
> *(`<div>` = H3, the diversity-control token. In the current proposal it sits in **Extensions /
> future work**; shown here to illustrate the coarse↔fine lever. The SFT label itself is the
> broad category-level query; the focused version is what low-`<div>` conditioning would target.)*

## Why this is the whole point

- **H1 (multi-intent):** one prompt, four queries, each serving a *different* need. The
  **Exploratory** query deliberately steps **outside** the sports profile (→ health), and the
  **Zeitgeist** query catches **this week's event** — both are clicks a single-objective
  "predict the next item" model would erase, because it only ever continues the dominant
  profile (sports).
- **H2 (which to trust):** the profile says *sports*, but the session + zeitgeist say *current
  events*. The **Zeitgeist** query follows the present, not the stale profile.
